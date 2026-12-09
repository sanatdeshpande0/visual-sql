"""Rung 5a eval: does track-interpolated presence close the recall gap?

For each video: build tracks, then compute narration recall twice — raw
per-frame presence vs track-interpolated presence (spans bridged <= 3s) —
at conf {0.05, 0.1, 0.2} x window {strict 3s, relaxed 15s}. Also reports
tracker health stats (tracks, links).
"""
import glob
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.ground_truth import load_narrations
from visual_sql.tracking import build_tracks, presence_set, presence_spans, present_at

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
NON_VISUAL = {"heat"}
WINDOWS = {"strict": 3.0, "relaxed": 15.0}
CONFS = [0.05, 0.1, 0.2]


def base(n):
    return n.split(":")[0].strip()


def recall(presence, narr, vocab, pad):
    hit = never = oov = 0
    for s in narr:
        b = base(s["noun"])
        if b in NON_VISUAL:
            continue
        if b not in vocab:
            oov += 1
            continue
        t = float(np.ceil(max(0.0, s["start_s"] - pad)))
        end = float(np.floor(s["stop_s"] + pad))
        found = any(present_at(presence, b, tt) for tt in np.arange(t, end + 0.5, 1.0))
        if found:
            hit += 1
        else:
            never += 1
    n = hit + never
    return (round(hit / n, 3) if n else None), n


def raw_presence(conn, video_id, conf):
    rows = conn.execute(
        "SELECT d.label, fr.t_sec FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "WHERE fr.video_id = ? AND d.confidence >= ?", (video_id, conf)).fetchall()
    pts = {}
    for label, t in rows:
        pts.setdefault(base(label), set()).add(round(float(t)))
    return {l: sorted(p) for l, p in pts.items()}


def main():
    prompts = set(pd.read_csv(os.path.join(ROOT, "data", "epic-annotations",
                                           "EPIC_100_noun_classes.csv"))["key"].astype(str)) | \
        {n.split(":")[0] for n in pd.read_csv(
            os.path.join(ROOT, "data", "epic-annotations",
                         "EPIC_100_train.csv")).noun.astype(str)}
    report = {}
    for db in sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.worldv3.db"))):
        vid = os.path.basename(db).split(".")[0]
        conn = sqlite3.connect(db)
        v_id = conn.execute("SELECT id FROM videos").fetchone()[0]
        stats = build_tracks(conn, v_id)
        narr = load_narrations(vid, os.path.join(ROOT, "data", "epic-annotations",
                                                 "EPIC_100_train.csv"))
        entry = {"tracker": stats, "windows": {}}
        for wname, pad in WINDOWS.items():
            for c in CONFS:
                raw = raw_presence(conn, v_id, c)  # already label -> sorted points
                interp = presence_set(presence_spans(conn, v_id, c))
                r_raw, n = recall(raw, narr, prompts, pad)
                r_int, _ = recall(interp, narr, prompts, pad)
                entry["windows"][f"{wname}@{c}"] = {
                    "n": n, "raw": r_raw, "interpolated": r_int}
        conn.close()
        report[vid] = entry
        w = entry["windows"]["strict@0.1"]
        print(f"[{vid}] tracks={stats['tracks']} links={stats['links']} "
              f"strict@0.1 raw={w['raw']} interp={w['interpolated']} (n={w['n']})",
              flush=True)

    out = os.path.join(ROOT, "data", "runs", "rung5a.tracking.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    # aggregate
    for wname in WINDOWS:
        for c in CONFS:
            raws, ints, ns = [], [], 0
            for e in report.values():
                d = e["windows"][f"{wname}@{c}"]
                if d["raw"] is not None:
                    raws.append(d["raw"] * d["n"]); ints.append(d["interpolated"] * d["n"])
                    ns += d["n"]
            print(f"ALL {wname}@{c}: raw={sum(raws)/ns:.3f} -> interp={sum(ints)/ns:.3f} (n={ns})")
    print("wrote", out)


if __name__ == "__main__":
    main()
