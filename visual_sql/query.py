"""Query orchestration: text-to-SQL with query-time vocabulary extension.

When a question names something no precomputed extractor vocabulary
contains ("how many mugs"), the precomputed schema can't answer it — that
is the federation's known blind spot. YOLO-World is open-vocabulary, so we
prompt it with the missing word(s) on the spot, tag the result
extractor='yw_adhoc', and re-ask. The schema grows to meet the question.
"""
import re
import sqlite3

from . import federated, text2sql
from .vocabs import SYNONYMS


def _schema_labels(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    labels = {r[0].lower() for r in conn.execute(
        "SELECT DISTINCT label FROM detections")}
    conn.close()
    return labels


_WORD = re.compile(r"^[a-z][a-z -]{1,30}$")
_STOP = {"the", "this", "that", "video", "scene", "frame", "frames",
         "when", "what", "which", "how", "many", "does", "appear",
         "visible", "show", "shows", "first", "last", "with", "and",
         "are", "there", "any", "same", "time", "second", "seconds",
         "like", "onto", "into", "from", "then", "them", "they", "their"}


def _rescue_query(question):
    """Deterministic fallback SQL for question shapes the 3B model reliably
    fumbles (text listings, 'interact around t'). Returns (kind, sql)."""
    q = question.lower()
    if re.search(r"\b(text|word|words|packaging|label say|writing|read)\b", q):
        return ("text", "SELECT text, COUNT(*) AS seen FROM ocr "
                "GROUP BY text ORDER BY seen DESC LIMIT 15")
    m = re.search(r"(\d+)\s*(?:s|sec|seconds?)", q)
    if m and re.search(r"\b(interact|touch|touching|hold|holding|use|using|"
                       r"near|around|working)\b", q):
        t = float(m.group(1))
        return ("interaction", f"""SELECT d.label, COUNT(*) AS n
FROM detections d JOIN frames fr ON fr.image_id = d.image_id
WHERE fr.t_sec BETWEEN {max(0.0, t - 5.0)} AND {t + 5.0}
  AND d.label NOT IN ('person', 'hand')
GROUP BY d.label ORDER BY n DESC LIMIT 10""")
    return (None, None)


def _candidates(question, sql_text, labels):
    """Words the asker/model wanted that the schema doesn't have."""
    cands = []
    for lit in re.findall(r"'([^']{2,40})'", sql_text or ""):
        lit = lit.replace("%", " ").strip().lower()
        if _WORD.match(lit) and lit not in _STOP and lit not in labels:
            cands.append(lit)
    words = [w for w in re.findall(r"[a-z]{3,}", question.lower())
             if w not in _STOP and w not in labels]
    cands.extend(words)
    cands.extend(f"{a} {b}" for a, b in zip(words, words[1:])
                 if f"{a} {b}" not in labels)
    return [c for c in dict.fromkeys(cands) if _WORD.match(c)][:4]


def smart_answer(db_path, question, on_progress=None):
    """Returns (result_dict, note_or_None)."""
    res = text2sql.answer(db_path, question)
    if res.get("ok") and res.get("rows"):
        return res, None
    # deterministic rescue before spending a YOLO reload on adhoc vocab
    kind, sql = _rescue_query(question)
    if sql:
        res2 = text2sql.run_sql(db_path, sql)
        if res2.get("ok") and res2.get("rows"):
            res2["template_kind"] = kind
            return res2, None
    labels = _schema_labels(db_path)
    if "ocr" not in (res.get("sql") or "").lower():
        literals = _candidates(question, res.get("sql", ""), labels)
    else:
        literals = []   # OCR question miss -> vocab extension can't help
    if not literals:
        return res, None
    if on_progress:
        on_progress(f"extending vocabulary on the fly: {', '.join(literals)}")
    classes = []
    for lit in literals:
        classes.append(lit)
        classes.extend(SYNONYMS.get(lit, []))
    found = federated.run_adhoc_classes(db_path, classes,
                                        on_progress=on_progress)
    if not found:
        return res, None
    _refresh_derived(db_path, on_progress)
    res2 = text2sql.answer(db_path, question)
    note = ("vocabulary extended on the fly (extractor `yw_adhoc`): " +
            ", ".join(f"'{c}' seen in {n} frames" for c, n in found.items()))
    return res2, note


def _refresh_derived(db_path, on_progress=None):
    """Recompile presence windows + object instances after new detections."""
    from . import compile as comp
    from . import instances
    if on_progress:
        on_progress("recompiling sessions + object instances…")
    try:
        comp.compile_views(db_path)
    except Exception:
        pass
    try:
        instances.cluster(db_path)
    except Exception:
        pass


def ensure_derived(db_path, on_progress=None):
    """Build derived tables if missing (older DBs). Idempotent."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    has = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    if "objects" in has and "presence_windows" in has:
        return False
    _refresh_derived(db_path, on_progress)
    return True
