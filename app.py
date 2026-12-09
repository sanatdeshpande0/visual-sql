"""Visual SQL — ask questions about images, answered by SQL over object detections.

Pipeline: image -> YOLOv8n detections -> SQLite -> NL question -> SQL -> answer.
Default translation mode is a transparent template parser (no API key required).
"""
import os
import sqlite3

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

from visual_sql import db as vdb
from visual_sql import detect as vdetect
from visual_sql import parser as vparser

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "sample_images")
DB_PATH = os.path.join(HERE, "visual_sql.db")

# ---------------------------------------------------------------- samples
def make_samples():
    """Bundled COCO val2017 sample images (real photos, multi-object scenes)."""
    import glob
    return sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.jpg")))


# ---------------------------------------------------------------- pipeline
_conn = vdb.init_db(DB_PATH)


def _annotate(image_path, detections):
    img = Image.open(image_path).convert("RGB")
    dr = ImageDraw.Draw(img)
    for d in detections:
        dr.rectangle([d["x1"], d["y1"], d["x2"], d["y2"]], outline="#D81B60", width=3)
        dr.text((d["x1"] + 3, d["y1"] + 3), f"{d['label']} {d['confidence']:.2f}", fill="#D81B60")
    return np.array(img)


def load_image(image_path):
    if image_path is None:
        return None, "Load an image first.", None, []
    dets = vdetect.detect(image_path)
    image_id = vdb.insert_image(_conn, image_path, *Image.open(image_path).size)
    vdb.insert_detections(_conn, image_id, dets)
    vdb.compute_relationships(_conn, image_id)
    rows = [[d["label"], d["confidence"]] for d in dets]
    status = (f"Detected **{len(dets)}** objects "
              f"(image #{image_id}). Ask a question below.")
    return _annotate(image_path, dets), status, image_id, rows


def _format_answer(intent, rows):
    if intent.startswith("count"):
        n = rows[0][0]
        return f"**{n}**."
    if intent.startswith("presence"):
        return f"**{rows[0][0].capitalize()}**."
    if intent.startswith("largest") or intent.startswith("smallest"):
        return f"**{rows[0][0]}**." if rows else "Nothing detected."
    if not rows:
        return "Nothing matching that was detected."
    labels = ", ".join(f"**{r[0]}**" for r in rows)
    return labels + "."


def ask(question, image_id):
    if image_id is None:
        return "", "", "Load an image first."
    if not question.strip():
        return "", "", "Type a question."
    try:
        intent, sql = vparser.parse(question, image_id)
    except vparser.Unanswerable as e:
        return "—", "—", f"*Unanswerable by this pipeline:* {e.reason}"
    try:
        rows = _conn.execute(sql).fetchall()
    except sqlite3.Error as e:
        return intent, sql, f"SQL execution error: {e}"
    return intent, sql, _format_answer(intent, rows)


# ---------------------------------------------------------------- UI
EXAMPLES = [
    "How many people are in the image?",
    "Is there a dog?",
    "What is left of the person?",
    "What is near the laptop?",
    "What is the biggest object?",
    "How many animals are there?",
    "List all objects",
    "What color is the car?",          # adversarial: attribute, expect UNANSWERABLE
    "Is the dog happy?",               # adversarial: emotion, expect UNANSWERABLE
]

with gr.Blocks(title="Visual SQL") as demo:
    gr.Markdown(
        "# Visual SQL\n"
        "Ask natural-language questions about an image. The answer is produced by **SQL "
        "executed over YOLOv8n object detections** — no vision-language model involved. "
        "Every answer shows the generated SQL, so the pipeline is fully auditable. "
        "Questions needing attributes, actions, or scene context are honestly refused."
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="filepath", label="Image (upload or pick a sample)")
            samples = gr.Gallery(value=make_samples(), label="Sample scenes",
                                 columns=4, height=160, allow_preview=False)
            annotated = gr.Image(label="Detections")
            det_table = gr.Dataframe(headers=["label", "confidence"], label="Detection table",
                                     interactive=False)
        with gr.Column(scale=1):
            status = gr.Markdown("Load an image to begin.")
            image_id_state = gr.State(None)
            question = gr.Textbox(label="Question", placeholder="What is left of the person?")
            ask_btn = gr.Button("Ask", variant="primary")
            intent_out = gr.Textbox(label="Matched intent")
            sql_out = gr.Code(label="Generated SQL", language="sql")
            answer_out = gr.Markdown(label="Answer")
            gr.Examples(EXAMPLES, inputs=question, label="Try these (last two are adversarial)")

    def on_sample(evt: gr.SelectData):
        return evt.value["image"]["path"]

    samples.select(on_sample, outputs=image_in)
    image_in.change(load_image, inputs=image_in,
                    outputs=[annotated, status, image_id_state, det_table])
    ask_btn.click(ask, inputs=[question, image_id_state],
                  outputs=[intent_out, sql_out, answer_out])
    question.submit(ask, inputs=[question, image_id_state],
                    outputs=[intent_out, sql_out, answer_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
