"""Rung 4 ablation: RAFT-small optical-flow stats per sampled frame.

Re-downloads raw videos (mirror fetch is seconds), computes flow between
consecutive 1-fps sampled frames at 448px height (RAFT-small on CPU — faster
than MPS at this size, per m1_extract findings), stores per-frame magnitude
stats in a flow_stats table keyed by (video_id, frame_idx), deletes raws.
"""
import glob
import os
import sqlite3
import sys

import cv2
import numpy as np
import torch
import torchvision.models.optical_flow as optical_flow
import torchvision.transforms.functional as TF
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
TARGET_H = 448
SAMPLE_FPS = 1.0


def load_raft():
    weights = optical_flow.Raft_Small_Weights.DEFAULT
    model = optical_flow.raft_small(weights=weights)
    model.to("cpu").eval()
    return model, weights.transforms()


def flow_stats_for_video(model, tf, mp4, stride):
    cap = cv2.VideoCapture(str(mp4))
    prev_small = None
    out = {}  # frame_idx -> (mag_mean, mag_p90)
    idx = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                small = cv2.resize(frame, (int(frame.shape[1] * TARGET_H / frame.shape[0]),
                                           TARGET_H))
                if prev_small is not None:
                    i1, i2 = tf(Image.fromarray(prev_small[:, :, ::-1]),
                                Image.fromarray(small[:, :, ::-1]))
                    # RAFT needs H,W divisible by 8; transforms return unbatched
                    _, h, w = i1.shape
                    i1 = TF.resize(i1, ((h // 8) * 8, (w // 8) * 8), antialias=True)
                    i2 = TF.resize(i2, ((h // 8) * 8, (w // 8) * 8), antialias=True)
                    fl = model(i1.unsqueeze(0), i2.unsqueeze(0))[-1][0]
                    mag = fl.pow(2).sum(0).sqrt().cpu().numpy()
                    out[idx] = (float(mag.mean()), float(np.percentile(mag, 90)))
                prev_small = small
            idx += 1
    cap.release()
    return out


def main():
    model, tf = load_raft()
    dbs = sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.worldv3.db")))
    print(f"{len(dbs)} DBs", flush=True)
    for db in dbs:
        vid = os.path.basename(db).split(".")[0]
        conn = sqlite3.connect(db)
        conn.execute("""CREATE TABLE IF NOT EXISTS flow_stats (
                            video_id INTEGER, frame_idx INTEGER,
                            mag_mean REAL, mag_p90 REAL)""")
        if conn.execute("SELECT COUNT(*) FROM flow_stats").fetchone()[0]:
            print(f"[{vid}] flow exists, skip", flush=True)
            conn.close()
            continue
        v_id = conn.execute("SELECT id FROM videos").fetchone()[0]
        fps = conn.execute("SELECT fps FROM videos WHERE id=?", (v_id,)).fetchone()[0]
        stride = max(1, int(round(fps / SAMPLE_FPS)))
        mp4 = hf_hub_download("awsaf49/epic_kitchens_100",
                              f"{vid[:3]}/videos/{vid}.MP4", repo_type="dataset",
                              local_dir=os.path.join(ROOT, "data", "epic-videos"))
        stats = flow_stats_for_video(model, tf, mp4, stride)
        os.remove(mp4)
        conn.executemany(
            "INSERT INTO flow_stats (video_id, frame_idx, mag_mean, mag_p90) VALUES (?,?,?,?)",
            [(v_id, fi, m, p) for fi, (m, p) in stats.items()])
        conn.commit()
        conn.close()
        print(f"[{vid}] flow stats for {len(stats)} pairs", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
