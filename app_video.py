"""Visual SQL for Video — demo app (rung ladder).

Rungs 1-7: template NL -> SQL over the detection DB, tripartite answer
(intent / SQL / result), raw-SQL passthrough for compositional questions.
Rung 8: anticipation ticker — a logistic-regression model fit at load time
on ALL videos' presence features (aggregate verb-onset target), rendered as
P(onset in next 10s) over the selected video, next to its preview.

Honest by construction: every rung labels itself with what bounds it, and
the parser abstains on anything outside its templates.
"""
import glob
import os
import re
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
from rung4_model import BIN_S, COUNT_VERBS, build_dataset, make_targets  # noqa: E402

import gradio as gr  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "..", "data", "runs")
DBS = sorted(glob.glob(os.path.join(RUNS, "*.worldv3.db")))
VIDEOS = {os.path.basename(p).split(".")[0]: p for p in DBS}
PREVIEWS = {v: os.path.join(RUNS, f"{v}.preview.mp4")
            for v in VIDEOS if os.path.exists(os.path.join(RUNS, f"{v}.preview.mp4"))}

RUNG_NOTES = {
    1: "existence — bounded by detector recall (relaxed 0.6-0.89)",
    2: "counting — label-level presence windows",
    3: "spatial relations — direction-correct inverses stored",
    4: "temporal presence — presence windows",
    5: "temporal order — first-appearance comparisons",
    6: "events — enter/exit from presence windows; near_hand from derived relations",
    7: "compositional — write raw SQL against the schema",
    8: "anticipation — P(verb onset in next 10s); modest but real (AP ~0.67)",
}

LABELS = {}
for _db in DBS:
    _c = sqlite3.connect(f"file:{_db}?mode=ro", uri=True)
    for (l,) in _c.execute("SELECT DISTINCT label FROM detections"):
        LABELS.setdefault(l.split(":")[0].strip(), set()).add(l)
    _c.close()
VOCAB = sorted(LABELS)


def _vid(conn):
    return conn.execute("SELECT id FROM videos").fetchone()[0]


def resolve_noun(word):
    return next(iter(LABELS[word])) if word in LABELS else word


def answer(video, question):
    q = question.strip().lower()
    conn = sqlite3.connect(f"file:{VIDEOS[video]}?mode=ro", uri=True)
    v = _vid(conn)
    out = {}

    def done(intent, sql, params, note=""):
        try:
            res = conn.execute(sql, params).fetchall()
        except sqlite3.Error as e:
            return intent, sql, f"SQL error: {e}", note
        return intent, sql, res[:20], note

    m = re.match(r"is there (?:a |an )?([\w :]+)\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        return done("existence (rung 1)",
                    "SELECT COUNT(*) > 0 FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? "
                    "AND d.confidence >= 0.1", (v, noun), RUNG_NOTES[1])
    m = re.match(r"when did (?:the |a )?([\w :]+) (?:first )?appear\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        return done("first appearance (rung 1)",
                    "SELECT MIN(fr.t_sec) FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? "
                    "AND d.confidence >= 0.1", (v, noun), RUNG_NOTES[1])
    m = re.match(r"how many times (?:was|did) (?:the |a )?([\w :]+) (?:appear|show up)\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        return done("counting presence windows (rung 2)",
                    "SELECT COUNT(*) FROM (SELECT 1 FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? AND "
                    "d.confidence >= 0.1 GROUP BY CAST(fr.t_sec AS INTEGER))",
                    (v, noun), RUNG_NOTES[2])
    m = re.match(r"what is (?:to )?the (left|right|above|below) of (?:the |a )?([\w :]+)\??$", q)
    if m:
        rel, noun = {"left": "left_of", "right": "right_of",
                     "above": "above", "below": "below"}[m.group(1)], resolve_noun(m.group(2).strip())
        return done("spatial relation (rung 3)",
                    "SELECT DISTINCT d2.label FROM relationships r "
                    "JOIN detections d1 ON d1.id = r.det1_id "
                    "JOIN detections d2 ON d2.id = r.det2_id "
                    "WHERE r.rel_type = ? AND d1.label = ?", (rel, noun), RUNG_NOTES[3])
    m = re.match(r"was there (?:a |an )?([\w :]+) between (\d+)s and (\d+)s\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        return done("temporal presence (rung 4)",
                    "SELECT COUNT(*) > 0 FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? "
                    "AND d.confidence >= 0.1 AND fr.t_sec BETWEEN ? AND ?",
                    (v, noun, float(m.group(2)), float(m.group(3))), RUNG_NOTES[4])
    m = re.match(r"did (?:the |a )?([\w :]+) appear before (?:the |a )?([\w :]+)\??$", q)
    if m:
        n1, n2 = resolve_noun(m.group(1).strip()), resolve_noun(m.group(2).strip())
        return done("temporal order (rung 5)",
                    "SELECT (SELECT MIN(fr.t_sec) FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? AND "
                    "d.confidence >= 0.1) < (SELECT MIN(fr.t_sec) FROM detections d JOIN "
                    "frames fr ON fr.image_id = d.image_id WHERE fr.video_id = ? AND "
                    "d.label = ? AND d.confidence >= 0.1)", (v, n1, v, n2), RUNG_NOTES[5])
    m = re.match(r"when did (?:the |a )?([\w :]+) (enter|exit|disappear)\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        edge = "MIN" if m.group(2) == "enter" else "MAX"
        return done("event time (rung 6)",
                    f"SELECT {edge}(fr.t_sec) FROM detections d JOIN frames fr ON "
                    "fr.image_id = d.image_id WHERE fr.video_id = ? AND d.label = ? "
                    "AND d.confidence >= 0.1", (v, noun), RUNG_NOTES[6])
    m = re.match(r"what (?:object )?is (?:the )?([\w :]+) (?:currently )?(?:holding|touching)\??$", q)
    if m:
        noun = resolve_noun(m.group(1).strip())
        return done("hand contact (rung 6, derived relation)",
                    "SELECT DISTINCT d1.label, COUNT(*) c FROM derived_relations dr "
                    "JOIN frames fr ON fr.image_id = dr.image_id "
                    "JOIN detections d1 ON d1.id = dr.det1_id "
                    "JOIN detections d2 ON d2.id = dr.det2_id "
                    "WHERE fr.video_id = ? AND dr.rel_type = 'near_hand' AND "
                    "d2.label LIKE 'hand%' AND d1.confidence >= 0.1 "
                    "GROUP BY d1.label ORDER BY c DESC LIMIT 10", (v,), RUNG_NOTES[6])
    if q.startswith("select"):
        return done("raw SQL (rung 7)", question, {}, RUNG_NOTES[7])
    return ("unanswerable", "-",
            f"pattern not in demo templates; try raw SQL (schema: images, frames, "
            f"videos, detections, relationships, derived_relations). "
            f"Detectable labels include: {', '.join(VOCAB[:25])}...", RUNG_NOTES[7])


# --- rung 8: anticipation ticker -------------------------------------------
_MODEL = {}


def _fit():
    from sklearn.linear_model import LogisticRegression
    data, top, _ = build_dataset(DBS, 0.1)
    X = np.vstack([data[v][0] for v in data])
    y = np.hstack([make_targets(data[v][1], data[v][2], None) for v in data])
    mdl = LogisticRegression(max_iter=2000).fit(X, y)
    _MODEL.update(mdl=mdl, data=data, top=top)


def ticker(video):
    if not _MODEL:
        _fit()
    import io
    feats, starts, narr = _MODEL["data"][video]
    proba = _MODEL["mdl"].predict_proba(feats)[:, 1]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.fill_between(starts, proba, step="mid", alpha=0.35)
    ax.step(starts, proba, where="mid", lw=1.4)
    for seg in narr:
        if seg["verb"] in COUNT_VERBS:
            ax.axvline(seg["start_s"], color="r", alpha=0.25, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("P(action onset in next 10s)")
    ax.set_title(f"{video} — blue: model, red: narrated action onsets")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


EXAMPLES = [
    "is there a knife?",
    "when did the pan first appear?",
    "how many times did the lid appear?",
    "what is to the left of the bowl?",
    "was there an oven between 10s and 30s?",
    "did the tap appear before the pan?",
    "when did the kettle exit?",
    "what is the hand touching?",
]


def build():
    with gr.Blocks(title="Visual SQL for Video") as demo:
        gr.Markdown("# Visual SQL for Video\nEvery answer shows its SQL. "
                    "Rung 8 is prediction over the factorized state — the honest ceiling.")
        with gr.Row():
            video = gr.Dropdown(sorted(VIDEOS), value=sorted(PREVIEWS or VIDEOS)[0],
                                label="video (32 extracted; previews where available)")
            rung = gr.Dropdown(list(RUNG_NOTES), value=1, label="rung")
        question = gr.Textbox(label="question", value=EXAMPLES[0])
        with gr.Row():
            intent = gr.Textbox(label="matched intent", interactive=False)
            sqlbox = gr.Textbox(label="SQL", interactive=False)
        result = gr.JSON(label="answer")
        note = gr.Textbox(label="rung note", interactive=False)
        gr.Examples(EXAMPLES, question)
        question.submit(answer, [video, question],
                        [intent, sqlbox, result, note])
        with gr.Row():
            tick_btn = gr.Button("rung 8: anticipation ticker")
            plot = gr.Image(label="anticipation")
        tick_btn.click(ticker, video, plot)
        preview = gr.Video(value=PREVIEWS[sorted(PREVIEWS)[0]] if PREVIEWS else None,
                           label="preview")
        video.change(lambda v: PREVIEWS.get(v), video, preview)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1",
                   server_port=int(os.environ.get("PORT", "7100")))
