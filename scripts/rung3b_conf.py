"""Fair conf-sweep: re-extract both extractors at conf=0.05, threshold at
query time. Also fixes the yolov8n vocabulary to its true capability set
(COCO-80), not the labels it happened to emit in one video.
"""
import json
import os
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.db import init_db
from visual_sql.ground_truth import PAD_S, load_narrations
from visual_sql.video_extract import extract_video

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
VIDEOS = ["P02_111", "P03_114", "P07_103"]
COCO_80 = {"person","bicycle","car","motorcycle","airplane","bus","train","truck",
           "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
           "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
           "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
           "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
           "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
           "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
           "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
           "potted plant","bed","dining table","toilet","tv","laptop","mouse",
           "remote","keyboard","cell phone","microwave","oven","toaster","sink",
           "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
           "toothbrush"}
THRESHOLDS = [0.05, 0.1, 0.2, 0.35]


def recall_at(conn, video_id, narrations, vocab, min_conf):
    hits = miss = oov = 0
    for seg in narrations:
        if seg["noun"] not in vocab:
            oov += 1
            continue
        got = conn.execute(
            "SELECT COUNT(*) FROM detections d "
            "JOIN frames fr ON fr.image_id = d.image_id "
            "WHERE fr.video_id = ? AND d.label = ? AND d.confidence >= ? "
            "AND fr.t_sec BETWEEN ? AND ?",
            (video_id, seg["noun"], min_conf,
             max(0.0, seg["start_s"] - PAD_S), seg["stop_s"] + PAD_S),
        ).fetchone()[0]
        hits, miss = (hits + 1, miss) if got else (hits, miss + 1)
    n = hits + miss
    return {"recall": round(hits / n, 3) if n else None, "n": n, "oov": oov}


def main():
    nouns = sorted(pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                            "EPIC_100_noun_classes.csv"))["key"].astype(str))
    world = YOLO(os.path.join(os.path.dirname(__file__), "..", "yolov8s-worldv2.pt"))
    world.set_classes(nouns)
    y8 = YOLO("yolov8n.pt")

    report = {}
    for vid in VIDEOS:
        mp4 = hf_hub_download("awsaf49/epic_kitchens_100",
                            f"{vid[:3]}/videos/{vid}.MP4", repo_type="dataset",
                            local_dir=os.path.join(ROOT, "data", "epic-videos"))
        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                  "EPIC_100_train.csv"))
        entry = {}
        for name, model, vocab in (("world", world, set(nouns)),
                                   ("yolov8n", y8, COCO_80)):
            db_path = os.path.join(ROOT, "data", "runs", f"{vid}.{name}_lo.db")
            conn = init_db(db_path)
            video_id, stats = extract_video(conn, mp4, sample_fps=1.0,
                                            conf=0.05, model=model)
            entry[name] = {
                "stats": stats,
                "recall_at": {str(t): recall_at(conn, video_id, narr, vocab, t)
                              for t in THRESHOLDS},
            }
            conn.close()
            print(f"[{vid}] {name} " + " ".join(
                f"r@{t}:{entry[name]['recall_at'][str(t)]['recall']}"
                for t in THRESHOLDS), flush=True)
        os.remove(mp4)
        report[vid] = entry

    out = os.path.join(ROOT, "data", "runs", "scorecard.confsweep.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
