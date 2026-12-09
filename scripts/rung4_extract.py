"""Rung 4a: select + extract 9 additional EPIC videos (eval-v3 configuration).

Selection: from the HF mirror's actual files, smallest MP4 per participant with
>=12 narrations and 60-420s duration, covering participants not already used.
Existing 3 videos (P02_111, P03_114, P07_103) are NOT re-extracted — their
worldv3 DBs are reused. Raws deleted after extraction; no previews for these
(re-generable; keeps the run fast).
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
import urllib.request

import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.db import init_db
from visual_sql.ground_truth import load_narrations
from visual_sql.video_extract import extract_video

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
HAVE = {"P02_111", "P03_114", "P07_103"}
TARGET_NEW = 9


def select_videos(n_more, have):
    with urllib.request.urlopen(
            "https://huggingface.co/api/datasets/awsaf49/epic_kitchens_100/tree/main?recursive=true",
            timeout=60) as r:
        tree = json.load(r)
    mp4s = {e["path"].rsplit("/", 1)[-1][:-4]: e["size"]
            for e in tree if e.get("path", "").endswith(".MP4")}
    vi = pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                  "EPIC_100_video_info.csv")).set_index("video_id")
    tr = pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                  "EPIC_100_train.csv"))
    narr = tr.groupby("video_id").size()
    cands = []
    for vid, size in mp4s.items():
        if vid in have or vid not in vi.index:
            continue
        dur = vi.loc[vid, "duration"]
        n = int(narr.get(vid, 0))
        part = vid.split("_")[0]
        if 60 <= dur <= 420 and n >= 12:
            cands.append((part, vid, size, dur, n))
    cands.sort(key=lambda c: c[2])  # smallest first
    picked, used_parts = [], set()
    for part, vid, size, dur, n in cands:  # round 1: one per new participant
        if part in used_parts or part in have_parts(have):
            continue
        picked.append((vid, round(size / 2**20), dur, n))
        used_parts.add(part)
        if len(picked) >= n_more:
            return picked
    for part, vid, size, dur, n in cands:  # round 2: fill with anything left
        if vid in {p[0] for p in picked}:
            continue
        picked.append((vid, round(size / 2**20), dur, n))
        if len(picked) >= n_more:
            break
    return picked


def have_parts(have):
    return {h.split("_")[0] for h in have}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--more", type=int, default=TARGET_NEW)
    args = ap.parse_args()
    have = {os.path.basename(p).split(".")[0]
            for p in glob.glob(os.path.join(ROOT, "data", "runs", "*.worldv3.db"))}
    picked = select_videos(args.more, have)
    print(f"selected {len(picked)}: {picked}", flush=True)
    prompts = sorted(set(
        pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                 "EPIC_100_noun_classes.csv"))["key"].astype(str))
        | {n.split(":")[0] for n in
           pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                    "EPIC_100_train.csv")).noun.astype(str)})
    model = YOLO(os.path.join(os.path.dirname(__file__), "..", "yolov8s-worldv2.pt"))
    model.set_classes(prompts)

    for vid, mb, dur, n in picked:
        dbp = os.path.join(ROOT, "data", "runs", f"{vid}.worldv3.db")
        if os.path.exists(dbp):
            print(f"[{vid}] db exists, skip", flush=True)
            continue
        mp4 = hf_hub_download("awsaf49/epic_kitchens_100",
                              f"{vid[:3]}/videos/{vid}.MP4", repo_type="dataset",
                              local_dir=os.path.join(ROOT, "data", "epic-videos"))
        conn = init_db(dbp)
        video_id, stats = extract_video(conn, mp4, sample_fps=1.0, conf=0.05, model=model)
        os.remove(mp4)
        print(f"[{vid}] {mb}MB {stats} (narrations={n})", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
