"""Rung 1 smoke test: synthetic 9s video from bundled COCO samples.

Checks the video schema + temporal layer end to end without any download:
per-frame detections, presence windows, first appearances, enter/exit events.
Assertions are structural (windows vs. raw per-frame counts must agree) so the
test doesn't depend on which specific labels YOLO finds.
"""
import glob
import os
import sqlite3
import sys
import tempfile

import cv2

from visual_sql.db import init_db
from visual_sql.temporal import enters_exits, first_appearances, presence_windows
from visual_sql.video_extract import extract_video

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 3.0
SEG_S = 3  # each sample image shown for 3s -> 3 segments, 9s total


def build_synthetic_video(path):
    imgs = sorted(glob.glob(os.path.join(HERE, "sample_images", "*.jpg")))[:3]
    assert len(imgs) == 3, "need the 3 bundled COCO samples"
    frames = [cv2.imread(p) for p in imgs]
    h = min(f.shape[0] for f in frames)
    frames = [cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)) for f in frames]
    w = max(f.shape[1] for f in frames)

    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        canvas = f if f.shape[1] == w else cv2.copyMakeBorder(
            f, 0, 0, 0, w - f.shape[1], cv2.BORDER_CONSTANT)
        for _ in range(int(FPS * SEG_S)):
            vw.write(canvas)
    vw.release()


def raw_label_frame_counts(conn, video_id):
    return conn.execute(
        """SELECT d.label, COUNT(*) FROM detections d
           JOIN frames fr ON fr.image_id = d.image_id
           WHERE fr.video_id = ? GROUP BY d.label""",
        (video_id,),
    ).fetchall()


def main():
    tmp = tempfile.mkdtemp(prefix="vsql_test_")
    vid_path = os.path.join(tmp, "synth.mp4")
    print("building synthetic video...")
    build_synthetic_video(vid_path)

    conn = init_db(":memory:")
    print("extracting (1 fps, 448px) on local device...")
    video_id, stats = extract_video(conn, vid_path, sample_fps=1.0)
    print(f"  stats: {stats}")
    assert 8 <= stats["frames_sampled"] <= 10, stats

    raw = dict(raw_label_frame_counts(conn, video_id))
    assert raw, "YOLO found nothing in synthetic video — check env"

    firsts = first_appearances(conn, video_id)
    assert set(firsts) == set(raw), "first_appearance labels != detected labels"
    assert all(0 <= t <= 9 for t in firsts.values())

    windows = presence_windows(conn, video_id)
    assert windows, "no presence windows"
    for label in raw:
        label_windows = [w for w in windows if w[0] == label]
        assert label_windows, f"missing windows for {label}"
        # 1. windows partition raw detections: counts must add up exactly
        assert sum(w[3] for w in label_windows) == raw[label], \
            f"{label}: window frames {sum(w[3] for w in label_windows)} != raw {raw[label]}"
        # 2. same-label windows must not overlap
        spans = sorted((w[1], w[2]) for w in label_windows)
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 < s2, f"{label}: overlapping windows"

    events = enters_exits(conn, video_id)
    n_enter = sum(1 for e in events if e[1] == "enter")
    n_exit = sum(1 for e in events if e[1] == "exit")
    assert n_enter == n_exit == len(windows), "enter/exit must mirror windows"

    # 3. a temporal SQL question end-to-end:
    #    "labels present in the first 3 seconds"
    early = {r[0] for r in conn.execute(
        """SELECT DISTINCT d.label FROM detections d
           JOIN frames fr ON fr.image_id = d.image_id
           WHERE fr.video_id = ? AND fr.t_sec < ?""",
        (video_id, SEG_S),
    )}
    assert early, "no detections in first segment — synthetic video suspicious"
    expected_early = {l for l, t in firsts.items() if t < SEG_S}
    assert early == expected_early, (early, expected_early)

    print(f"\nOK — {len(raw)} labels, {len(windows)} windows, "
          f"{len(events)} events; early-segment labels: {sorted(early)}")
    print("sample windows (first 5):")
    for w in windows[:5]:
        print(f"  {w[0]:<12} {w[1]:6.2f}s -> {w[2]:6.2f}s  ({w[3]} frames)")
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
