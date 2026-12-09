"""Rung 3: yolo-world (EPIC 300-noun prompts) extraction + comparison scoring.

Re-downloads the 3 raw videos (mirror fetch is seconds), extracts with
yolov8s-worldv2, and scores the same auto-derived question suite with the
full EPIC noun vocabulary as the answerable set. Also computes the cleaner
primary metric both extractors: per-narration-segment recall — was the
narrated noun detected within [start-PAD, stop+PAD]?
"""
import json
import os
import sqlite3
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.db import init_db
from visual_sql.ground_truth import (PAD_S, build_questions, load_narrations,
                                     score_questions)
from visual_sql.video_extract import extract_video

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
VIDEOS = ["P02_111", "P03_114", "P07_103"]


def epic_nouns():
    df = pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                  "EPIC_100_noun_classes.csv"))
    return sorted(df["key"].astype(str).tolist())


def narration_recall(conn, video_id, narrations, device_vocab):
    """Fraction of narration segments whose noun was detected in-window.

    Only counts segments whose noun is in the extractor's vocabulary —
    asking yolov8n about 'tap' is a guaranteed miss, not a detector error.
    """
    hits = miss = oov = 0
    for seg in narrations:
        if seg["noun"] not in device_vocab:
            oov += 1
            continue
        got = conn.execute(
            "SELECT COUNT(*) FROM detections d "
            "JOIN frames fr ON fr.image_id = d.image_id "
            "WHERE fr.video_id = ? AND d.label = ? AND fr.t_sec BETWEEN ? AND ?",
            (video_id, seg["noun"], max(0.0, seg["start_s"] - PAD_S),
             seg["stop_s"] + PAD_S),
        ).fetchone()[0]
        if got:
            hits += 1
        else:
            miss += 1
    n = hits + miss
    return {"recall": round(hits / n, 3) if n else None, "n_in_vocab": n,
            "out_of_vocab": oov, "hits": hits, "miss": miss}


def main():
    nouns = epic_nouns()
    print(f"{len(nouns)} EPIC noun classes loaded", flush=True)
    model = YOLO(os.path.join(os.path.dirname(__file__), "..", "yolov8s-worldv2.pt"))
    model.set_classes(nouns)

    scorecard = {}
    for vid in VIDEOS:
        mp4 = hf_hub_download("awsaf49/epic_kitchens_100",
                            f"{vid[:3]}/videos/{vid}.MP4", repo_type="dataset",
                            local_dir=os.path.join(ROOT, "data", "epic-videos"))
        db_path = os.path.join(ROOT, "data", "runs", f"{vid}.worlds.db")
        conn = init_db(db_path)
        video_id, stats = extract_video(conn, mp4, sample_fps=1.0, model=model)
        print(f"[{vid}] world stats {stats}", flush=True)
        os.remove(mp4)

        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        qs = build_questions(video_id, narr, nouns)
        results, acc = score_questions(conn, qs)
        recall = narration_recall(conn, video_id, narr, set(nouns))

        # same recall metric on the yolov8n DB for a like-for-like comparison
        conn8 = sqlite3.connect(os.path.join(ROOT, "data", "runs", f"{vid}.yolov8n.db"))
        vid8 = conn8.execute("SELECT id FROM videos").fetchone()[0]
        vocab8 = {r[0] for r in conn8.execute("SELECT DISTINCT label FROM detections")}
        coco_vocab8 = vocab8  # detections only contain what it can emit
        recall8 = narration_recall(conn8, vid8, narr, coco_vocab8)
        conn8.close()

        scorecard[vid] = {"world": {"accuracy": acc, "recall": recall,
                                    "stats": stats, "n_questions": len(qs)},
                          "yolov8n": {"recall": recall8}}
        print(f"[{vid}] world recall {recall} | yolov8n recall {recall8}", flush=True)
        conn.close()

    out = os.path.join(ROOT, "data", "runs", "scorecard.world.json")
    with open(out, "w") as f:
        json.dump(scorecard, f, indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
