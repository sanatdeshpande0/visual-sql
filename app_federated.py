"""Federated Visual SQL — upload a video, parse it with several vision
models, query the union of their schemas in plain English.

Extractors: yw_kitchen (300-class EPIC vocab), yw_food (ingredients),
yw_coco (generic objects) — one YOLO-World model, three prompt sets —
plus OCR. SQL is generated locally by Qwen2.5-Coder-3B (MLX) from a
per-video schema digest, then executed read-only with guards.
"""
import glob
import html
import os
import shutil
import sqlite3
import sys
import urllib.parse

import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from visual_sql import federated as fed
from visual_sql import query, text2sql

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "data", "runs")
EPIC_CSV = os.path.join(ROOT, "data", "epic-annotations", "EPIC_100_train.csv")

EPIC_VIDEOS = sorted(os.path.basename(p).split(".")[0]
                     for p in glob.glob(os.path.join(RUNS, "*.worldv3.db")))

SAMPLES = [
    "rung 3 · what packaging text is visible in the scene?",
    "rung 5 · how many distinct bottles are in the video?",
    "rung 5b · when is the pan visible?",
    "rung 3 · what appears alongside the bottle?",
    "rung 1 · what tends to be spatially near what?",
]

GT_PAD_S = 5.0


def preview_for(key):
    """Native HTML5 <video> — Gradio's custom player mishandles play
    on some Safari/Chrome builds; the plain tag does not."""
    if not key:
        return "<em>pick a video or upload one</em>"
    p = os.path.join(RUNS, f"{key}.preview.mp4")
    if not os.path.exists(p):
        return "<em>no preview on disk</em>"
    src = urllib.parse.quote(
        f"/gradio_api/file={os.path.normpath(p)}")
    name = html.escape(key)
    return (
        f"<div style='font-size:13px;color:#888;margin-bottom:4px'>{name}"
        f".preview.mp4</div>"
        f"<video controls playsinline preload='metadata' src='{src}' "
        f"style='width:100%;max-height:320px;background:#000;"
        f"border-radius:8px'></video>")


def load_narrations(vid):
    import pandas as pd
    df = pd.read_csv(EPIC_CSV)
    df = df[df["video_id"] == vid]
    out = []
    for _, r in df.iterrows():
        h, m, s = r["start_timestamp"].split(":")
        start = int(h) * 3600 + int(m) * 60 + float(s)
        h, m, s = r["stop_timestamp"].split(":")
        stop = int(h) * 3600 + int(m) * 60 + float(s)
        out.append({"verb": str(r["verb"]), "noun": str(r["noun"]),
                    "start_s": start, "stop_s": stop})
    return out


def gt_panel(key):
    if key.startswith("up_") or not os.path.exists(fed.fed_path(key)):
        return "Process a video that has a federated DB to see ground truth."
    narr = load_narrations(key)
    if not narr:
        return "No narrations for this video."
    conn = sqlite3.connect(f"file:{fed.fed_path(key)}?mode=ro", uri=True)
    vid = conn.execute("SELECT id FROM videos").fetchone()[0]
    hits = miss = oov = 0
    rows = []
    for seg in narr:
        got = conn.execute(
            "SELECT COUNT(*) FROM detections d JOIN frames fr ON "
            "fr.image_id = d.image_id WHERE fr.video_id = ? AND "
            "d.extractor = 'yw_kitchen' AND d.label = ? AND fr.t_sec "
            "BETWEEN ? AND ?",
            (vid, seg["noun"], max(0.0, seg["start_s"] - GT_PAD_S),
             seg["stop_s"] + GT_PAD_S)).fetchone()[0]
        ok = "✅" if got else "—"
        if seg["noun"] not in {l for (l,) in conn.execute(
                "SELECT DISTINCT label FROM detections WHERE extractor="
                "'yw_kitchen'")}:
            ok, oov = "OOV", oov + 1
        else:
            hits, miss = (hits + 1, miss) if got else (hits, miss + 1)
        rows.append(f"| {seg['start_s']:7.1f}s | {seg['verb']} {seg['noun']} "
                    f"| {ok} |")
    conn.close()
    n = hits + miss
    recall = f"{hits / n:.2f}" if n else "n/a"
    head = (f"Kitchen-extractor narration recall (±{GT_PAD_S:.0f}s window): "
            f"**{recall}** ({hits}/{n}, {oov} out-of-vocab)\n\n"
            f"| time | narration | detected |\n|---|---|---|")
    return "\n".join([head] + rows)


def stats_panel(key):
    p = fed.fed_path(key)
    if not os.path.exists(p):
        return ("No federated schema yet. Click **Process** — YOLO-World ×3 "
                "passes + OCR, ~1 min per minute of video on this machine.")
    s = fed.federated_stats(p)
    lines = [f"frames sampled: **{s['frames']}** (1 fps)", ""]
    names = {"yw_kitchen": "kitchen (300-class)", "yw_food": "food/ingredients",
             "yw_coco": "generic (COCO)", "ocr": "OCR"}
    for ext, n in sorted(s["extractors"].items()):
        lines.append(f"- **{names.get(ext, ext)}**: {n:,} detections")
    lines.append(f"- **OCR**: {s['ocr_rows']:,} text boxes")
    from visual_sql import instances as inst
    istats = inst.instance_stats(p)
    if istats["objects"]:
        top = ", ".join(f"{l}({c})" for l, c in istats["by_label"][:8])
        lines.append(f"- **distinct objects**: {istats['objects']} "
                     f"(de-duped across re-entries) — top: {top}")
    return "\n".join(lines)


def md_table(columns, rows):
    if not columns:
        return "_empty result_"
    esc = lambda v: str(v).replace("|", "\\|")
    head = "| " + " | ".join(esc(c) for c in columns) + " |"
    sep = "|" + "---|" * len(columns)
    body = ["| " + " | ".join(esc(v) for v in r) + " |" for r in rows[:15]]
    more = [f"\n_({len(rows)} rows, showing 15)_"] if len(rows) > 15 else []
    return "\n".join([head, sep] + body) + "".join(more)


def answer_parts(res, question=""):
    """(nl_answer_or_None, raw_markdown) — two windows: templated + raw."""
    sql_block = f"```sql\n{res.get('sql', '')}\n```"
    if not res.get("ok"):
        return None, f"{sql_block}\n\n**Error:** {res['error']}"
    if not res.get("rows"):
        return ("I couldn't find anything in the schema that answers "
                "this — the video may not contain it, or no extractor "
                "vocabulary covers it."), \
               f"{sql_block}\n\n_no rows matched._"
    from visual_sql import nlg
    nl = nlg.summarize(question, res["columns"], res["rows"],
                       res.get("template_kind"))
    return nl, f"{sql_block}\n\n{md_table(res['columns'], res['rows'])}"


def chat_submit(message, history, key, raw):
    if not message.strip():
        return history, key, "", raw
    if not key:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant",
             "content": "Pick or upload a video first — I need a schema "
                        "before I can write SQL."}]
        return history, key, "", raw
    if not os.path.exists(fed.fed_path(key)):
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant",
                              "content": f"Building the federated schema for "
                                         f"**{key}** first (YOLO-World ×3 + "
                                         f"OCR) — one moment…"}]
        yield history, key, "", raw
        if key.startswith("up_"):
            history = history[:-1] + [
                {"role": "assistant",
                 "content": "This upload hasn't been processed yet — click "
                            "**Process upload** on the left first."}]
            yield history, key, "", raw
            return
        try:
            fed.ensure_federated_epic(key)
        except Exception as e:
            history = history + [{"role": "assistant",
                                  "content": f"Processing failed: {e}"}]
            yield history, key, "", raw
            return
    history = history + [{"role": "user", "content": message}]
    yield history, key, "", raw
    dbp = fed.fed_path(key)
    try:
        if query.ensure_derived(dbp):
            history = history + [{"role": "assistant",
                                  "content": "Indexing object instances + "
                                             "presence sessions for this "
                                             "video (~1 min)…"}]
            yield history, key, "", raw
    except Exception as e:
        print(f"ensure_derived failed: {e}", file=sys.stderr)
    try:
        res, note = query.smart_answer(fed.fed_path(key), message)
        nl, raw_md = answer_parts(res, message)
        content = nl or "_no template fit — see raw rows_"
        if note:
            content += f"\n\n*ℹ️ {note} — re-queried with the extended schema.*"
        history = history + [{"role": "assistant", "content": content}]
        raw = raw_md
    except Exception as e:
        history = history + [{"role": "assistant",
                              "content": f"text-to-SQL failed: `{e}`"}]
    yield history, key, "", raw


def process_upload(file, progress=gr.Progress()):
    if file is None:
        return "Upload a video file first.", None, ""
    src = file.name
    name = os.path.basename(getattr(file, "orig_name", None) or src)
    key = "up_" + "".join(c if c.isalnum() else "_" for c in name)[:60]
    dest = os.path.join(fed.UPLOADS, name)
    os.makedirs(fed.UPLOADS, exist_ok=True)
    if not os.path.exists(dest):
        shutil.copyfile(src, dest)
    progress(0.1, desc="sampling frames, running YOLO-World ×3 + OCR…")
    db, preview = fed.build_federated_upload(
        name, dest, on_progress=lambda m: progress(0.2, desc=m))
    return (f"Done: **{name}** → federated schema ready "
            f"(`{os.path.basename(db)}`).", preview_for(key), key)


def pick_video(vid):
    return vid


CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
#col-left { border-right: 1px solid #2a2a2e; padding-right: 18px; }
footer { display: none !important; }
"""


def build():
    with gr.Blocks(title="Federated Visual SQL") as demo:
        key_state = gr.State("")
        gr.Markdown(
            "# Federated Visual SQL\n"
            "Upload a kitchen video — or pick an EPIC-KITCHENS clip — and "
            "ask questions in English. Several vision models each contribute "
            "a partial schema (kitchenware, ingredients, generic objects, "
            "in-scene text); a local code model turns your question into SQL "
            "over the **union** of them. Every answer shows its query.")
        with gr.Row():
            with gr.Column(scale=5, elem_id="col-left"):
                vid = gr.Dropdown(EPIC_VIDEOS, value=None,
                                  label="EPIC-KITCHENS video")
                up = gr.File(label="…or upload a video (mp4/mov)",
                             file_types=["video"])
                gr.Markdown("**preview**")
                preview = gr.HTML(preview_for(""))
                process_btn = gr.Button("Process upload", variant="primary")
                status = gr.Markdown("")
                stats = gr.Markdown("Pick a video or upload one to begin.")
            with gr.Column(scale=7):
                chat = gr.Chatbot(height=420, label="answer (plain English)")
                q = gr.Textbox(label="question",
                               placeholder="what text from packaging is "
                                           "visible in the scene?")
                gr.Examples(SAMPLES, q)
                with gr.Accordion("raw SQL + rows (auditable)", open=False):
                    raw = gr.Markdown("_ask something to see the query "
                                      "behind the answer_")
        with gr.Accordion("Ground truth — EPIC narrations vs kitchen "
                          "extractor", open=False):
            gt = gr.Markdown("Pick a processed EPIC video.")

        def on_pick(v):
            return (v or "", preview_for(v),
                    stats_panel(v) if v else
                    "Pick a video or upload one to begin.",
                    gt_panel(v) if v else "Pick a processed EPIC video.")

        vid.change(on_pick, vid, [key_state, preview, stats, gt])
        process_btn.click(process_upload, up, [status, preview, key_state])
        q.submit(chat_submit, [q, chat, key_state, raw],
                 [chat, key_state, q, raw])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1",
                   server_port=int(os.environ.get("PORT", "7100")),
                   allowed_paths=[RUNS, fed.UPLOADS],
                   theme=gr.themes.Soft(primary_hue="slate",
                                        neutral_hue="slate"),
                   css=CSS)
