"""Score already-extracted rung-2 DBs against narrations (no re-extraction)."""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.ground_truth import build_questions, load_narrations, score_questions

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

def main():
    scorecard = {}
    for vid in VIDEOS:
        db_path = os.path.join(ROOT, "data", "runs", f"{vid}.yolov8n.db")
        conn = sqlite3.connect(db_path)
        video_id = conn.execute("SELECT id FROM videos").fetchone()[0]
        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        qs = build_questions(video_id, narr, sorted(COCO_VOCAB))
        results, acc = score_questions(conn, qs)
        conn.close()
        scorecard[vid] = {"narrations": len(narr), "n_questions": len(qs),
                          "accuracy": acc,
                          "failures": [{k: r[k] for k in ("type", "question", "answer", "gt")}
                                       for r in results if not r["correct"]]}
        print(vid, acc, flush=True)
    out = os.path.join(ROOT, "data", "runs", "scorecard.yolov8n.json")
    with open(out, "w") as f:
        json.dump(scorecard, f, indent=2)
    print("wrote", out)

if __name__ == "__main__":
    main()
