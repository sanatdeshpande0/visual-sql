"""Schema-aware text-to-SQL over a federated video DB.

Local Qwen2.5-Coder-3B (MLX, 4-bit) generates one guarded SELECT from a
per-video schema digest; execution is read-only, single-statement, timeout-
bounded. The digest is the critical piece: the model never sees 758 raw
labels, only the per-video top-k that actually fired.
"""
import os
import re
import sqlite3
import threading

MODEL_ID = os.environ.get(
    "T2SQL_MODEL", "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit")
TOP_LABELS = 30
TOP_OCR = 25

_llm = None

TABLES_DDL = """\
frames(image_id, frame_idx, t_sec)          -- one row per sampled second
images(id, path, width, height)
detections(image_id, label, confidence, x1,y1,x2,y2, cx, cy, area, extractor)
  extractor: 'yw_kitchen' fine kitchenware (300-class EPIC vocab),
             'yw_food' ingredients/packaging, 'yw_coco' generic objects
ocr(image_id, text, confidence, x1,y1,x2,y2)  -- in-scene text (OCR)
relationships(image_id, det1_id, det2_id, rel_type)
  rel_type in left_of/right_of/above/below/near (kitchen pass only)
[IF PRESENT] presence_windows(label, extractor, t_enter, t_exit, n_frames)
  -- pre-merged presence sessions (gaps > 3s split). Use for "was/when is
  -- X visible" — query this table DIRECTLY by label; do not join it back
  -- to detections or objects (that re-multiplies the rows).
[IF PRESENT] cooccurrence(label_a, label_b, shared_frames)
  -- labels seen in the same frame >= 3 times. Use for "is X next to/with Y".
[IF PRESENT] objects(object_id, label, t_first, t_last, n_sightings)
  -- one row per DISTINCT PHYSICAL OBJECT (appearance-embedded, de-duped
  -- across re-entries). detections.object_id points here."""

JOIN_HOWTO = """\
Time:    JOIN frames fr ON fr.image_id = d.image_id, filter fr.t_sec
Space:   d.cx/d.cy or IoU-style overlap on x1..y2
Extractors join on the SAME image_id (same instant, same pixels).
OCR matching is case-insensitive: LOWER(o.text) LIKE '%...%'
Relationships: r.rel_type='left_of' means det2 is left of det1 — bind BOTH
ends: JOIN detections d2 ON d2.id = r.det2_id (not just fr.image_id).
Counting distinct things: SELECT COUNT(*) FROM objects WHERE label='mug'
  (or COUNT(DISTINCT d.object_id) FROM detections d ...).
  Do NOT count detection rows to answer "how many objects"."""

EXAMPLE = """\
Question: which frames show a bottle and the word milk in the same frame?
```sql
SELECT fr.t_sec
FROM frames fr
JOIN detections d ON d.image_id = fr.image_id AND d.label = 'bottle'
JOIN ocr o ON o.image_id = fr.image_id AND LOWER(o.text) LIKE '%milk%'
GROUP BY fr.t_sec
LIMIT 25
```

Question: how many mugs are in the video?
```sql
SELECT COUNT(*) FROM objects WHERE label = 'mug'
```"""


def load_model():
    global _llm
    if _llm is None:
        from mlx_lm import load
        _llm = load(MODEL_ID)
    return _llm


def unload_model():
    global _llm
    _llm = None


def schema_digest(conn):
    """Compact per-video schema: tables, top labels per extractor, top OCR."""
    lines = [TABLES_DDL, "", JOIN_HOWTO, ""]
    n_frames, t_max = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(t_sec),0) FROM frames").fetchone()
    lines.append(f"frames: {n_frames} sampled at 1 fps, video length "
                 f"{t_max:.0f}s")
    for ext, n in conn.execute(
            "SELECT extractor, COUNT(*) FROM detections GROUP BY extractor "
            "ORDER BY 2 DESC"):
        top = conn.execute(
            "SELECT label, COUNT(*) c FROM detections WHERE extractor=? "
            "GROUP BY label ORDER BY c DESC LIMIT ?", (ext, TOP_LABELS))
        words = ", ".join(f"{l}({c})" for l, c in top)
        lines.append(f"\n[{ext}] {n} detections; top labels: {words}")
    ocr_top = conn.execute(
        "SELECT LOWER(text) t, COUNT(*) c FROM ocr GROUP BY t "
        "ORDER BY c DESC LIMIT ?", (TOP_OCR,)).fetchall()
    if ocr_top:
        lines.append("\n[ocr] texts seen: " +
                     ", ".join(f"{t}({c})" for t, c in ocr_top))
    has = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "objects" in has:
        objs = conn.execute(
            "SELECT label, COUNT(*) c FROM objects GROUP BY label "
            "ORDER BY c DESC LIMIT 15").fetchall()
        total = conn.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
        lines.append(f"\n[objects] {total} distinct physical objects "
                     "(de-duped across re-entries): " +
                     ", ".join(f"{l}({c})" for l, c in objs))
    if "presence_windows" in has:
        n_pw = conn.execute(
            "SELECT COUNT(*) FROM presence_windows").fetchone()[0]
        lines.append(f"[sessions] presence_windows: {n_pw} presence "
                     "sessions pre-compiled (gaps > 3s split)")
    return "\n".join(lines)


SYSTEM = """You generate exactly one short SQLite SELECT (at most 15 lines) for a
video-analysis DB.
Rules:
- Reply with one ```sql code block and nothing else.
- SELECT (or WITH ... SELECT) only. No INSERT/UPDATE/DELETE/DDL/PRAGMA/ATTACH.
- Always join detections/ocr to frames via image_id when time matters.
- Prefer GROUP BY + ORDER BY over bare SELECT *; add LIMIT 25 unless asked.
- Labels are lowercase; OCR text may be noisy — use LIKE, not = .
- Questions like "what text/words are visible" -> list ocr.text directly
  (SELECT text, confidence FROM ocr ORDER BY confidence DESC). Do NOT add
  LIKE filters for the sentence's subject ("packaging", "label", ...).
- If the question references something not in the schema, use the closest
  label from the digest. Never invent tables or columns.

{example}"""


def _generate_sql(messages, max_tokens=320):
    model, tokenizer = load_model()
    from mlx_lm import generate
    from mlx_lm.generate import make_sampler
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=0.2, top_p=0.9)
    out = generate(model, tokenizer, prompt=prompt,
                   max_tokens=max_tokens, verbose=False, sampler=sampler)
    m = re.search(r"```sql\s*(.*?)```", out, re.S)
    return (m.group(1) if m else out).strip()


def question_to_sql(conn, question, max_tokens=320):
    digest = schema_digest(conn)
    messages = [
        {"role": "system", "content": SYSTEM.format(example=EXAMPLE)},
        {"role": "user", "content": f"Schema digest for this video:\n"
                                    f"{digest}\n\nQuestion: {question}"},
    ]
    return _generate_sql(messages, max_tokens)


_FORBIDDEN = re.compile(
    r"\b(attach|pragma|vacuum|insert|update|delete|drop|alter|create|"
    r"replace|exec|import|export|load_extension)\b", re.I)


def guard_sql(sql):
    """Return (ok, cleaned_sql_or_error)."""
    s = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    s = s.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", s, re.I):
        return False, "only SELECT/WITH statements are allowed"
    if ";" in s:
        return False, "multiple statements are not allowed"
    if _FORBIDDEN.search(s):
        return False, "statement uses a forbidden keyword"
    if "limit" not in s.lower():
        s += "\nLIMIT 100"
    return True, s


def run_sql(db_path, sql, timeout_s=10):
    ok, s = guard_sql(sql)
    if not ok:
        return {"ok": False, "error": s, "sql": sql}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    timer = threading.Timer(timeout_s, conn.interrupt)
    timer.start()
    try:
        cur = conn.execute(s)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(100)
        return {"ok": True, "sql": s, "columns": cols,
                "rows": [list(r) for r in rows]}
    except sqlite3.Error as e:
        return {"ok": False, "sql": s, "error": str(e)}
    finally:
        timer.cancel()
        conn.close()


def answer(db_path, question, attempts=2):
    """Generate SQL, execute; on error or empty result, feed the failure
    back once and let the model fix its own query."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        digest = schema_digest(conn)
    finally:
        conn.close()
    messages = [
        {"role": "system", "content": SYSTEM.format(example=EXAMPLE)},
        {"role": "user", "content": f"Schema digest for this video:\n"
                                    f"{digest}\n\nQuestion: {question}"},
    ]
    res = None
    for attempt in range(attempts):
        sql = _generate_sql(messages)
        res = run_sql(db_path, sql)
        if res.get("ok") and res.get("rows"):
            return res
        if attempt < attempts - 1:
            if res.get("ok"):
                fb = "it returned 0 rows. Check the digest: use real label "
                fb += "names (they may be compound like 'spatula' or "
                fb += "'pepper:chilli'), match OCR with LIKE, and don't "
                fb += "over-filter."
            else:
                fb = f"it failed: {res.get('error')}."
            messages += [
                {"role": "assistant",
                 "content": f"```sql\n{res.get('sql', sql)}\n```"},
                {"role": "user",
                 "content": f"That query is wrong — {fb} Rewrite the SQL."},
            ]
    return res
