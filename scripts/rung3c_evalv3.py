"""Eval v3: fair open-vocab comparison.

Fixes over v2/B2:
1. Noun normalization on BOTH sides (narrations and detected labels):
   EPIC colon-compounds ("bowl:raspberry", "box:ice:cream") reduce to their
   base form ("bowl", "box"). Matching is on the base form.
2. Prompt vocabulary = 300 official classes UNION base forms of all narration
   nouns in the train split (open-vocab capability; no per-test-video leakage).
3. Non-visual narrations excluded from scoring and reported separately
   ("heat" is not an object you can detect).
4. Strict (+-3s) and relaxed (+-15s) windows both reported — EPIC narration
   timestamps are known-imprecise, and we sample at 1 fps.
5. Conf threshold swept at query time over detections stored at conf>=0.05.
"""
import csv
import json
import os
import sqlite3
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.db import init_db
from visual_sql.ground_truth import load_narrations
from visual_sql.video_extract import extract_video

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
VIDEOS = ["P02_111", "P03_114", "P07_103"]
CLASSES = sorted(pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                          "EPIC_100_noun_classes.csv"))["key"].astype(str))
NON_VISUAL = {"heat"}  # narrations that name no detectable object
THRESHOLDS = [0.05, 0.1, 0.2, 0.35]
WINDOWS = {"strict": 3.0, "relaxed": 15.0}


def base_form(noun: str) -> str:
    """'bowl:raspberry' -> 'bowl'; 'spoon:wooden' -> 'spoon'."""
    return noun.split(":")[0].strip()


def train_base_nouns():
    out = set()
    with open(os.path.join(ROOT, "data", "epic-annotations", "EPIC_100_train.csv")) as f:
        for r in csv.DictReader(f):
            out.add(base_form(r["noun"]))
    return out


def fetch_hits(conn, video_id, min_conf):
    """t_sec -> {base label: best confidence} from the world DB."""
    rows = conn.execute(
        "SELECT fr.t_sec, d.label, d.confidence FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "WHERE fr.video_id = ? AND d.confidence >= ?",
        (video_id, min_conf),
    ).fetchall()
    hits = {}
    for t, label, conf in rows:
        b = base_form(label)
        if conf > hits.get(t, {}).get(b, -1):
            hits.setdefault(t, {})[b] = conf
    return hits


def evaluate(conn, video_id, narrations, prompts):
    """Returns {window: {threshold: recall_stats}} + exclusion counts."""
    narr_in = [s for s in narrations if base_form(s["noun"]) in prompts]
    excl = {"non_visual": sorted({s["noun"] for s in narrations
                                  if base_form(s["noun"]) in NON_VISUAL})}
    per_t = {str(t): fetch_hits(conn, video_id, t) for t in THRESHOLDS}
    out = {}
    for wname, pad in WINDOWS.items():
        out[wname] = {}
        for t in THRESHOLDS:
            hits_map = per_t[str(t)]
            hit = never = elsewhere = 0
            for s in narr_in:
                if base_form(s["noun"]) in NON_VISUAL:
                    continue
                a, b = s["start_s"] - pad, s["stop_s"] + pad
                in_win = any(base_form(s["noun"]) in labels
                             for tt, labels in hits_map.items() if a <= tt <= b)
                if in_win:
                    hit += 1
                else:
                    any_time = any(base_form(s["noun"]) in labels
                                   for labels in hits_map.values())
                    elsewhere += any_time
                    never += (not any_time)
            n = hit + never + elsewhere
            out[wname][str(t)] = {"recall": round(hit / n, 3) if n else None,
                                  "n": n, "never_detected": never,
                                  "timing_miss": elsewhere}
    return out, excl, len(narr_in)


def main():
    prompts = sorted(set(CLASSES) | train_base_nouns())
    print(f"{len(prompts)} prompts (300 classes + {len(prompts) - 300} narration base nouns)",
          flush=True)
    model = YOLO(os.path.join(os.path.dirname(__file__), "..", "yolov8s-worldv2.pt"))
    model.set_classes(prompts)

    report = {}
    for vid in VIDEOS:
        mp4 = hf_hub_download("awsaf49/epic_kitchens_100",
                            f"{vid[:3]}/videos/{vid}.MP4", repo_type="dataset",
                            local_dir=os.path.join(ROOT, "data", "epic-videos"))
        conn = init_db(os.path.join(ROOT, "data", "runs", f"{vid}.worldv3.db"))
        video_id, stats = extract_video(conn, mp4, sample_fps=1.0, conf=0.05, model=model)
        os.remove(mp4)
        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        sweep, excl, n_in = evaluate(conn, video_id, narr, set(prompts))
        conn.close()
        report[vid] = {"stats": stats, "n_narrations_scored": n_in,
                       "excluded": excl, "sweep": sweep}
        for w in WINDOWS:
            line = " ".join(f"r@{t}:{sweep[w][str(t)]['recall']}"
                            for t in THRESHOLDS)
            print(f"[{vid}] {w:7} {line}", flush=True)

    out = os.path.join(ROOT, "data", "runs", "scorecard.evalv3.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
