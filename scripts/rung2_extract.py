"""Rung 2 runner: extract 3 EPIC videos with yolov8n, auto-eval vs narrations.

Writes per-video SQLite DBs under data/runs/ and a JSON scorecard under
data/runs/scorecard.yolov8n.json. Raw MP4s are deleted after extraction +
a small 3 fps preview is written (ground rule #2); re-download is ~seconds.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.db import init_db
from visual_sql.ground_truth import build_questions, load_narrations, score_questions
from visual_sql.video_extract import extract_video

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
VIDEOS = ["P02_111", "P03_114", "P07_103"]
COCO_VOCAB = {"person","bicycle","car","motorcycle","bus","train","truck","boat",
              "bench","bird","cat","dog","horse","sheep","cow","backpack","umbrella",
              "handbag","tie","suitcase","bottle","wine glass","cup","fork","knife",
              "spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot",
              "hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
              "dining table","toilet","tv","laptop","mouse","remote","keyboard",
              "cell phone","microwave","oven","toaster","sink","refrigerator","book",
              "clock","vase","scissors","teddy bear","toothbrush"}


def make_preview(video_path, out_path, fps=3.0, h=448):
    """Re-encode at low fps/resolution with cv2 (no ffmpeg dependency)."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / fps)))
    vw = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            small = cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]), h))
            if vw is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(str(out_path), fourcc, fps,
                                     (small.shape[1], small.shape[0]))
            vw.write(small)
        idx += 1
    cap.release()
    if vw:
        vw.release()


def main():
    os.makedirs(os.path.join(ROOT, "data", "runs"), exist_ok=True)
    scorecard = {}
    for vid in VIDEOS:
        mp4 = os.path.join(ROOT, "data", "epic-videos", vid[:3], "videos",
                           f"{vid}.MP4")
        db_path = os.path.join(ROOT, "data", "runs", f"{vid}.yolov8n.db")
        print(f"[{vid}] extracting...", flush=True)
        conn = init_db(db_path)
        video_id, stats = extract_video(conn, mp4, sample_fps=1.0)
        print(f"[{vid}] stats {stats}", flush=True)

        preview = os.path.join(ROOT, "data", "runs", f"{vid}.preview.mp4")
        make_preview(mp4, preview)
        os.remove(mp4)
        print(f"[{vid}] raw deleted, preview at {preview}", flush=True)

        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        vocab_here = COCO_VOCAB | {n for n in COCO_VOCAB}
        qs = build_questions(video_id, narr, sorted(vocab_here))
        results, acc = score_questions(conn, qs)
        conn.close()
        scorecard[vid] = {"narrations": len(narr), "stats": stats,
                          "n_questions": len(qs), "accuracy": acc,
                          "failures": [r for r in results if not r["correct"]]}
        print(f"[{vid}] accuracy: {acc}", flush=True)

    out = os.path.join(ROOT, "data", "runs", "scorecard.yolov8n.json")
    with open(out, "w") as f:
        json.dump(scorecard, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
