"""Instance identity from appearance embeddings (Tier 2).

Why not motion: at 1 fps egocentric, geometric tracking is information-free
(Gate 5a falsification — 27K tracks, mostly 1-2 observations). Identity
across re-entry needs an appearance cue. This module:

1. Embeds every detection crop with CLIP ViT-B/32 (cached HF weights,
   torch/MPS, no training).
2. Clusters per label in time order: greedy assignment to the most similar
   active cluster centroid (cosine >= TAU, gap <= MAX_GAP_S); else a new
   cluster. Deterministic, seconds per video.
3. Writes objects(object_id, label, t_first, t_last, n_sightings) and stamps
   detections.object_id.

Known limit: two visually identical mugs cluster together. That's the
label-level ambiguity made visible, not hidden.
"""
import os
import sqlite3
import struct

import numpy as np

from .video_extract import pick_device

TAU = 0.75          # cosine similarity to link a sighting to an instance
                    # (measured on P02_111: same-object p50~0.79-0.91 across
                    # egocentric viewpoints; 0.88 over-split into 50 bottles
                    # in a video with ~1-2 real ones)
MAX_GAP_S = 30.0    # re-entries beyond this never link
BATCH = 32
CLIP_ID = "openai/clip-vit-base-patch32"

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = os.path.join(ROOT, "data", "runs")

_model = None
_proc = None


def _load_clip():
    global _model, _proc
    if _model is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        _proc = CLIPProcessor.from_pretrained(CLIP_ID)
        _model = CLIPModel.from_pretrained(CLIP_ID).to(pick_device())
        _model.eval()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return _model, _proc


def unload_clip():
    global _model, _proc
    _model, _proc = None, None
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _embed_crops(crops):
    import torch
    model, proc = _load_clip()
    with torch.no_grad():
        inputs = proc(images=crops, return_tensors="pt",
                      padding=True).to(pick_device())
        out = model.get_image_features(**inputs)
        feats = getattr(out, "pooler_output", out)
        if feats.shape[-1] == 768:  # unprojected vision hidden state
            feats = model.visual_projection(feats)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.float().cpu().numpy().astype(np.float16)


def embed_missing(db_path, on_progress=None):
    """Embed all detections lacking an embedding row. Returns count."""
    vid = os.path.basename(db_path).replace(".fdb.sqlite", "")
    preview = os.path.join(RUNS, f"{vid}.preview.mp4")
    if not os.path.exists(preview):
        return 0
    import cv2
    conn = sqlite3.connect(db_path)
    have = {r[0] for r in conn.execute("SELECT det_id FROM embeddings")}
    rows = conn.execute(
        "SELECT d.id, d.image_id, d.x1, d.y1, d.x2, d.y2, fr.t_sec "
        "FROM detections d JOIN frames fr ON fr.image_id = d.image_id "
        "WHERE d.confidence >= 0.1 ORDER BY fr.t_sec").fetchall()
    todo = [r for r in rows if r[0] not in have]
    if not todo:
        conn.close()
        return 0
    t_to_dets = {}
    for r in todo:
        t_to_dets.setdefault(round(r[6] * 3), []).append(r)  # preview fps=3
    cap = cv2.VideoCapture(preview)
    done = 0
    idx = 0
    batch_ids, batch_crops = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = t_to_dets.get(idx)
        if dets:
            h, w = frame.shape[:2]
            for det in dets:
                _id, _img, x1, y1, x2, y2, _t = det
                xa, ya = max(0, int(x1)), max(0, int(y1))
                xb, yb = min(w, int(x2)), min(h, int(y2))
                if xb - xa < 4 or yb - ya < 4:
                    continue
                batch_ids.append(_id)
                batch_crops.append(
                    cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2RGB))
            if len(batch_ids) >= BATCH:
                done += _flush(conn, batch_ids, batch_crops)
                batch_ids, batch_crops = [], []
                if on_progress:
                    on_progress(f"embedding crops: {done}/{len(todo)}")
        idx += 1
    cap.release()
    if batch_ids:
        done += _flush(conn, batch_ids, batch_crops)
    conn.close()
    return done


def _flush(conn, ids, crops):
    vecs = _embed_crops(crops)
    conn.executemany(
        "INSERT OR REPLACE INTO embeddings (det_id, vec) VALUES (?, ?)",
        [(i, v.tobytes()) for i, v in zip(ids, vecs)])
    conn.commit()
    return len(ids)


def cluster(db_path, tau=TAU, max_gap=MAX_GAP_S, on_progress=None,
            extractor=None):
    """Assign detections.object_id. Returns n objects.

    extractor=None (default): cluster across all extractors, write the
    canonical `objects` table, stamp detections.object_id.
    extractor=<name>: cluster only that extractor's detections and write
    `objects_x(object_id, label, extractor, ...)` with a disjoint id space —
    used to support per-extractor toggling in the static demo.
    """
    conn = sqlite3.connect(db_path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(detections)")}
    if "object_id" not in cols:
        conn.execute("ALTER TABLE detections ADD COLUMN object_id INTEGER")
        conn.commit()
    conn.execute(
        "CREATE TABLE IF NOT EXISTS embeddings ("
        " det_id INTEGER PRIMARY KEY, vec BLOB NOT NULL)")
    if extractor is None:
        conn.execute("CREATE TABLE IF NOT EXISTS objects ("
                     " object_id INTEGER PRIMARY KEY, label TEXT NOT NULL,"
                     " t_first REAL, t_last REAL, n_sightings INTEGER)")
        conn.execute("DELETE FROM objects")      # stale rows from prior taus
        conn.execute("UPDATE detections SET object_id = NULL")
    else:
        conn.execute("CREATE TABLE IF NOT EXISTS objects_x ("
                     " object_id INTEGER PRIMARY KEY, label TEXT NOT NULL,"
                     " extractor TEXT NOT NULL,"
                     " t_first REAL, t_last REAL, n_sightings INTEGER)")
        conn.execute("DELETE FROM objects_x WHERE extractor = ?",
                     (extractor,))
    conn.commit()
    embed_missing(db_path, on_progress)
    ext_clause = "" if extractor is None else " AND d.extractor = ?"
    ext_args = () if extractor is None else (extractor,)
    labels = [r[0] for r in conn.execute(
        "SELECT DISTINCT d.label FROM detections d WHERE "
        "d.confidence >= 0.1" + ext_clause, ext_args)]
    n_objects = 0
    if extractor is not None:
        base = conn.execute(
            "SELECT COALESCE(MAX(object_id), -1) FROM objects_x").fetchone()[0]
        n_objects = base + 1
    for label in labels:
        rows = conn.execute(
            "SELECT d.id, fr.t_sec, e.vec FROM detections d "
            "JOIN frames fr ON fr.image_id = d.image_id "
            "JOIN embeddings e ON e.det_id = d.id "
            "WHERE d.label = ? AND d.confidence >= 0.1" + ext_clause +
            " ORDER BY fr.t_sec", (label,) + ext_args).fetchall()
        if not rows:
            continue
        centroids = []   # (vec float16->float32 normalized, t_last)
        assign = []
        for det_id, t, blob in rows:
            v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            n = np.linalg.norm(v) or 1.0
            v = v / n
            best, best_s = -1, -1.0
            for i, (c, t_last) in enumerate(centroids):
                if t - t_last > max_gap:
                    continue
                s = float(np.dot(v, c))
                if s > best_s:
                    best, best_s = i, s
            if best >= 0 and best_s >= tau:
                c, t_last = centroids[best]
                centroids[best] = (0.9 * c + 0.1 * v, t)
                assign.append((det_id, best))
            else:
                centroids.append((v, t))
                assign.append((det_id, len(centroids) - 1))
        # object_ids are global: offset by current max
        base = n_objects
        local_of = dict(assign)
        # aggregate objects
        agg = {}
        for det_id, t, _ in rows:
            o = agg.setdefault(base + local_of[det_id], [t, t, 0])
            o[0] = min(o[0], t)
            o[1] = max(o[1], t)
            o[2] += 1
        if extractor is None:
            conn.executemany(
                "UPDATE detections SET object_id = ? WHERE id = ?",
                [(base + local, det_id) for det_id, local in assign])
            conn.executemany(
                "INSERT OR REPLACE INTO objects VALUES (?,?,?,?,?)",
                [(oid, label, a[0], a[1], a[2]) for oid, a in agg.items()])
        else:
            conn.executemany(
                "INSERT OR REPLACE INTO objects_x VALUES (?,?,?,?,?,?)",
                [(oid, label, extractor, a[0], a[1], a[2])
                 for oid, a in agg.items()])
        n_objects += len(centroids)
        if on_progress:
            on_progress(f"instances: {label} -> {len(centroids)}")
    if extractor is None:
        conn.execute("INSERT OR REPLACE INTO instance_meta VALUES "
                     "('tau', ?)", (str(tau),))
    conn.commit()
    conn.close()
    return n_objects


def instance_stats(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT label, COUNT(*) FROM objects GROUP BY label "
            "ORDER BY 2 DESC LIMIT 12").fetchall()
        n = conn.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
    except sqlite3.Error:
        rows, n = [], 0
    conn.close()
    return {"objects": n, "by_label": rows}
