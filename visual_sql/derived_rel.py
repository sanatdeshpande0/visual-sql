"""Phase 1: derived relations from geometry — no new models.

Adds a derived_relations table per frame with heuristic relation types the
base schema lacks and the prediction rung wants:

  near_hand  — object box within touch distance of a `hand` box (edge gap
               < 8% of image diagonal, or any overlap). THE action feature:
               "hand holding container" is what pour/shake/put-in lack.
  contact    — any two non-hand boxes touching (IoU > 0.02 or edge gap
               < 1.5% of diagonal). Capped per frame (cluttered kitchens
               produce quadratic blowups).
  on_top     — object bottom edge near container top edge with horizontal
               overlap (classic support heuristic; 2D-fragile, documented).

`inside` (containment) was evaluated and dropped: any small object whose
centroid falls in any 2x-larger box fired ~30k times per video in cluttered
frames — noise, not signal. Containment needs depth or amodal boxes.

All are heuristics over 2D boxes at 448px — precision is bounded by
geometry, and that is stated wherever they're used.
"""
import sqlite3

import numpy as np

EDGE_NEAR_HAND = 0.08
EDGE_CONTACT = 0.015
ON_TOP_GAP = 0.05
CONTACT_CAP = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS derived_relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    det1_id INTEGER NOT NULL,
    det2_id INTEGER NOT NULL,
    rel_type TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_drel_image ON derived_relations(image_id);
"""


def _edge_gap(a, b):
    """Minimum gap between box edges (0 if overlapping)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return float(np.hypot(dx, dy))


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def compute_derived(conn: sqlite3.Connection, video_id: int):
    """Populate derived_relations for all frames of a video. Returns counts."""
    conn.executescript(SCHEMA)
    conn.execute("DELETE FROM derived_relations WHERE image_id IN "
                 "(SELECT image_id FROM frames WHERE video_id = ?)", (video_id,))
    frames = conn.execute(
        "SELECT fr.image_id, i.width, i.height FROM frames fr "
        "JOIN images i ON i.id = fr.image_id WHERE fr.video_id = ?",
        (video_id,)).fetchall()
    counts = {"near_hand": 0, "contact": 0, "on_top": 0, "inside": 0}
    for image_id, w, h in frames:
        diag = float(np.hypot(w, h)) or 1.0
        dets = conn.execute(
            "SELECT id, label, x1, y1, x2, y2 FROM detections WHERE image_id = ?",
            (image_id,)).fetchall()
        if len(dets) < 2:
            continue
        hands = [d for d in dets if d[1].split(":")[0].strip() == "hand"]
        objs = [d for d in dets if d[1].split(":")[0].strip() != "hand"]
        rows = []
        # near_hand: object <-> hand
        for o in objs:
            for hd in hands:
                if _edge_gap(o[2:6], hd[2:6]) < EDGE_NEAR_HAND * diag:
                    rows.append((image_id, o[0], hd[0], "near_hand"))
                    counts["near_hand"] += 1
        # contact: non-hand pairs, closest-first, capped
        cand = []
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                if a[1].split(":")[0] == b[1].split(":")[0]:
                    continue
                gap = _edge_gap(a[2:6], b[2:6])
                if gap < EDGE_CONTACT * diag or _iou(a[2:6], b[2:6]) > 0.02:
                    cand.append((gap, a[0], b[0]))
        cand.sort()
        for _gap, id1, id2 in cand[:CONTACT_CAP]:
            rows.append((image_id, id1, id2, "contact"))
            counts["contact"] += 1
        # on_top / inside: object vs larger box
        for o in objs:
            oa = (o[4] - o[2]) * (o[5] - o[3])
            for c in objs:
                if c[0] == o[0]:
                    continue
                ca = (c[4] - c[2]) * (c[5] - c[3])
                if ca < 1.5 * oa:
                    continue
                ox1, oy1, ox2, oy2 = o[2:6]
                cx1, cy1, cx2, cy2 = c[2:6]
                h_overlap = min(ox2, cx2) - max(ox1, cx1)
                if 0 <= (cy1 - oy2) < ON_TOP_GAP * diag and \
                        h_overlap > 0.5 * (ox2 - ox1):
                    rows.append((image_id, o[0], c[0], "on_top"))
                    counts["on_top"] += 1
        conn.executemany(
            "INSERT INTO derived_relations (image_id, det1_id, det2_id, rel_type) "
            "VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    return counts


def hand_contact_features(conn: sqlite3.Connection, video_id: int, starts,
                          min_conf: float, bin_s: float, top_nouns):
    """Per-bin [near-hand count per top-noun (log1p)] + 3 relation totals."""
    n_bins = len(starts)
    n_idx = {n: i for i, n in enumerate(top_nouns)}
    feats = np.zeros((n_bins, len(top_nouns) + 3))
    rows = conn.execute(
        "SELECT fr.t_sec, d.label, dr.rel_type FROM derived_relations dr "
        "JOIN frames fr ON fr.image_id = dr.image_id "
        "JOIN detections d ON d.id = dr.det1_id "
        "WHERE fr.video_id = ? AND d.confidence >= ?",
        (video_id, min_conf)).fetchall()
    col = {t: len(top_nouns) + i for i, t in
           enumerate(("near_hand", "contact", "on_top"))}
    for t, label, rel in rows:
        b = min(int(t // bin_s), n_bins - 1)
        feats[b, col[rel]] += 1
        if rel == "near_hand":
            base = label.split(":")[0].strip()
            if base in n_idx:
                feats[b, n_idx[base]] += 1
    feats[:, :len(top_nouns)] = np.log1p(feats[:, :len(top_nouns)])
    return feats
