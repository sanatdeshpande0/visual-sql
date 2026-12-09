"""Rung 5a: tracking-lite — inference-only instance matching across frames.

Per label, match detections between consecutive sampled frames with the
Hungarian algorithm on cost = 0.7*(1-IoU) + 0.3*(centroid_dist/diag);
reject cost > 0.5. No appearance model, no learning — deliberately a floor
tracker. Two purposes:
  1. Presence interpolation: a track observed before and after a gap <=
     INTERP_GAP_S long counts as present throughout (occlusions, 1 fps
     sampling misses).
  2. Instance-level motion features for the anticipation matrix.
"""
import bisect
import sqlite3

import numpy as np
from scipy.optimize import linear_sum_assignment

INTERP_GAP_S = 3.0
REJECT_COST = 0.5
MAX_AGE = 2  # frames a track may go unobserved and still be matchable


def _iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def build_tracks(conn: sqlite3.Connection, video_id: int):
    """Populate det_tracks(det_id, track_id). Returns stats dict."""
    conn.execute("""CREATE TABLE IF NOT EXISTS det_tracks (
                        det_id INTEGER PRIMARY KEY, track_id INTEGER)""")
    conn.execute("""DELETE FROM det_tracks WHERE det_id IN (
                        SELECT d.id FROM detections d
                        JOIN frames fr ON fr.image_id = d.image_id
                        WHERE fr.video_id = ?)""", (video_id,))
    frames = conn.execute(
        "SELECT id, t_sec FROM frames WHERE video_id = ? ORDER BY t_sec",
        (video_id,)).fetchall()
    dims = conn.execute(
        "SELECT width, height FROM images i JOIN frames fr ON fr.image_id = i.id "
        "WHERE fr.video_id = ? LIMIT 1", (video_id,)).fetchone()
    diag = float(np.hypot(dims[0], dims[1])) if dims else 1000.0

    next_tid = [1]
    active = {}  # label -> list of dict(track_id, bbox, age, last_frame)
    n_links = 0
    for fi, (frame_id, _t) in enumerate(frames):
        dets = conn.execute(
            "SELECT id, label, x1, y1, x2, y2 FROM detections WHERE image_id = ?",
            (frame_id,)).fetchall()
        by_label = {}
        for d in dets:
            by_label.setdefault(d[1], []).append(d)
        for label, dlist in by_label.items():
            tracks = [tr for tr in active.get(label, []) if fi - tr["last_frame"] <= MAX_AGE]
            active[label] = tracks
            assigns = []
            if tracks and dlist:
                cost = np.zeros((len(tracks), len(dlist)))
                for i, tr in enumerate(tracks):
                    cx1, cy1 = tr["bbox"][0] + tr["bbox"][2], tr["bbox"][1] + tr["bbox"][3]
                    for j, d in enumerate(dlist):
                        iou = _iou(tr["bbox"], d[2:6])
                        cx2, cy2 = d[2] + d[4], d[3] + d[5]
                        dist = float(np.hypot(cx2 - cx1, cy2 - cy1)) / 2 / diag
                        cost[i, j] = 0.7 * (1 - iou) + 0.3 * dist
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    if cost[i, j] <= REJECT_COST:
                        assigns.append((i, j))
            used_t, used_d = {i for i, _ in assigns}, {j for _, j in assigns}
            for i, j in assigns:
                tr = tracks[i]
                assigns_row = dlist[j]
                conn.execute("INSERT OR REPLACE INTO det_tracks VALUES (?, ?)",
                             (assigns_row[0], tr["track_id"]))
                tr["bbox"] = assigns_row[2:6]
                tr["age"] = fi - tr["last_frame"]
                tr["last_frame"] = fi
                n_links += 1
            for j, d in enumerate(dlist):
                if j in used_d:
                    continue
                tid = next_tid[0]; next_tid[0] += 1
                conn.execute("INSERT OR REPLACE INTO det_tracks VALUES (?, ?)", (d[0], tid))
                tracks.append({"track_id": tid, "bbox": d[2:6], "age": 0, "last_frame": fi})
    conn.commit()
    n_tracks = conn.execute("SELECT COUNT(DISTINCT track_id) FROM det_tracks").fetchone()[0]
    return {"tracks": n_tracks, "links": n_links}


def presence_spans(conn: sqlite3.Connection, video_id: int, min_conf: float,
                   interp_gap_s: float = INTERP_GAP_S):
    """label -> sorted [(t_start, t_end)] presence spans, interpolated per track.

    A track's span runs from its first to last observation; gaps between
    consecutive observations of the SAME track <= interp_gap_s are bridged.
    """
    rows = conn.execute(
        "SELECT d.label, fr.t_sec, dt.track_id FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "JOIN det_tracks dt ON dt.det_id = d.id "
        "WHERE fr.video_id = ? AND d.confidence >= ? "
        "ORDER BY dt.track_id, fr.t_sec", (video_id, min_conf)).fetchall()
    spans = {}
    start = prev = None
    cur_label = cur_tid = None
    for label, t, tid in rows:
        label = label.split(":")[0].strip()  # match on base form everywhere
        if tid != cur_tid or (prev is not None and t - prev > interp_gap_s):
            if cur_tid is not None:
                spans.setdefault(cur_label, []).append((start, prev))
            start, cur_label, cur_tid = t, label, tid
        prev = t
    if cur_tid is not None:
        spans.setdefault(cur_label, []).append((start, prev))
    return {l: sorted(s) for l, s in spans.items()}


def presence_set(spans, grid_step: float = 1.0):
    """label -> sorted list of present time points on a grid (for fast lookup)."""
    out = {}
    for label, sp in spans.items():
        pts = set()
        for a, b in sp:
            pts.update(np.arange(np.floor(a), np.ceil(b) + grid_step, grid_step))
        out[label] = sorted(pts)
    return out


def present_at(presence, label, t, tol: float = 0.51):
    pts = presence.get(label)
    if not pts:
        return False
    i = bisect.bisect_left(pts, t)
    return (i < len(pts) and abs(pts[i] - t) <= tol) or \
           (i > 0 and abs(pts[i - 1] - t) <= tol)


def track_motion_features(conn: sqlite3.Connection, video_id: int, starts,
                          min_conf: float, bin_s: float):
    """Per-bin [n_active_tracks, track_enters, track_exits, mean_displacement].

    Displacement = bbox-center movement between consecutive observations of a
    track, averaged over tracks observed in the bin.
    """
    rows = conn.execute(
        "SELECT fr.t_sec, dt.track_id, d.x1, d.y1, d.x2, d.y2 FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "JOIN det_tracks dt ON dt.det_id = d.id "
        "WHERE fr.video_id = ? AND d.confidence >= ? "
        "ORDER BY dt.track_id, fr.t_sec", (video_id, min_conf)).fetchall()
    n_bins = len(starts)
    feats = np.zeros((n_bins, 4))
    last = {}  # track_id -> (t, cx, cy)
    for t, tid, x1, y1, x2, y2 in rows:
        b = min(int(t // bin_s), n_bins - 1)
        feats[b, 0] += 1
        if tid in last:
            lt, lx, ly = last[tid]
            if t - lt <= INTERP_GAP_S:
                disp = float(np.hypot((x1 + x2) / 2 - lx, (y1 + y2) / 2 - ly))
                feats[b, 3] += disp
        last[tid] = (t, (x1 + x2) / 2, (y1 + y2) / 2)
    prev_active = set()
    seen_in_bin = set()
    for t, tid, *_ in rows:
        b = min(int(t // bin_s), n_bins - 1)
        if (b, tid) not in seen_in_bin:
            seen_in_bin.add((b, tid))
            if tid not in prev_active:
                feats[b, 1] += 1
            prev_active.add(tid)
    return feats
