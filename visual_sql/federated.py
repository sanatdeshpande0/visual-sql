"""Federated multi-extractor pipeline: several vision models, one schema.

Every extractor writes against the same frame index, so cross-extractor
queries are plain SQL joins on image_id (space) or t_sec (time).

For the 32 EPIC videos the existing worldv3 DB supplies the kitchen pass
(detections copied in, extractor='yw_kitchen'); the extra passes run on the
3 fps preview clips at exactly the original 1 fps sampling instants
(preview frame j has t = j/3, so j % 3 == 0 aligns with integer seconds).
For uploads, everything runs from the raw file at 1 fps.
"""
import os

# torch (YOLO) and onnxruntime (RapidOCR) each link their own libomp; without
# this, importing both in one process can abort. Documented workaround.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import shutil
import sqlite3
import subprocess

import cv2

from .db import (compute_relationships, finalize_video, init_db, insert_image,
                 insert_video, link_frame)
from .video_extract import _resize_h, pick_device
from .vocabs import YOLO_EXTRACTORS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = os.path.join(ROOT, "data", "runs")
FED = os.path.join(ROOT, "data", "federated")
UPLOADS = os.path.join(ROOT, "data", "uploads")
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "yolov8s-worldv2.pt")
CONF = 0.05  # matches the stored worldv3 extractions

_yolo = None
_ocr = None


def get_yolo(fresh=False):
    """Return the shared YOLO-World model.

    fresh=True reloads weights and clears the MPS cache. Needed because this
    torch build corrupts MPS text-embedding storage after ~2 set_classes
    calls in one process ("Placeholder storage has not been allocated");
    a fresh model gets a clean budget per vocabulary pass.
    """
    global _yolo
    if fresh:
        del _yolo
        _yolo = None
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(WEIGHTS)
    return _yolo


def get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def fed_path(video_key):
    return os.path.join(FED, f"{video_key}.fdb.sqlite")


def migrate(conn):
    """Add federated columns/tables to a (copied or fresh) DB."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(detections)")}
    if "extractor" not in cols:
        conn.execute("ALTER TABLE detections ADD COLUMN extractor "
                     "TEXT NOT NULL DEFAULT 'yw_kitchen'")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ocr (
            id INTEGER PRIMARY KEY,
            image_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            confidence REAL,
            x1 REAL, y1 REAL, x2 REAL, y2 REAL,
            FOREIGN KEY (image_id) REFERENCES images(id)
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_det_label ON detections(label)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ocr_text ON ocr(text)")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(detections)")}
    if "object_id" not in cols:
        conn.execute("ALTER TABLE detections ADD COLUMN object_id INTEGER")
    conn.commit()


def _insert_dets(conn, image_id, rows, extractor):
    conn.executemany(
        "INSERT INTO detections (image_id, label, confidence, x1, y1, x2, y2,"
        " cx, cy, area, extractor) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(image_id, d["label"], d["confidence"], d["x1"], d["y1"], d["x2"],
          d["y2"], (d["x1"] + d["x2"]) / 2, (d["y1"] + d["y2"]) / 2,
          (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]), extractor) for d in rows])


def _iter_source_frames(source, t_map=None, sample_fps=1.0):
    """Yield (t_sec, resized_bgr) for frames of source at sample_fps.

    If t_map (t_sec -> image_id) is given, only yields instants present in
    t_map (used to align preview decode with pre-existing frame rows).
    """
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / sample_fps)))
    idx, done = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            t = idx / fps
            if t_map is None or any(abs(t - k) < 0.2 for k in t_map):
                yield t, _resize_h(frame, 448), idx
                done += 1
        idx += 1
    cap.release()


def run_yolo_pass(conn, source, extractor, t_map=None, on_progress=None,
                  classes=None):
    model = get_yolo(fresh=True)  # work around the MPS set_classes budget
    model.set_classes(classes or YOLO_EXTRACTORS[extractor]())
    device = pick_device()
    n = 0
    for t, frame, idx in _iter_source_frames(source, t_map):
        image_id = t_map.get(round(t)) if t_map is not None else None
        if t_map is not None and image_id is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = model.predict(rgb, conf=CONF, device=device, verbose=False)[0]
        rows = [{"label": r.names[int(b.cls)], "confidence": round(float(b.conf), 3),
                 "x1": float(b.xyxy[0][0]), "y1": float(b.xyxy[0][1]),
                 "x2": float(b.xyxy[0][2]), "y2": float(b.xyxy[0][3])}
                for b in r.boxes]
        if t_map is not None:
            _insert_dets(conn, image_id, rows, extractor)
        n += 1
        if on_progress:
            on_progress(f"{extractor}: {n} frames")
    conn.commit()
    return n


def run_ocr(conn, source, t_map=None, on_progress=None):
    ocr = get_ocr()
    n = 0
    for t, frame, idx in _iter_source_frames(source, t_map):
        image_id = None
        if t_map is not None:
            image_id = t_map.get(round(t))
            if image_id is None:
                continue
        res, _ = ocr(frame)
        if res:
            conn.executemany(
                "INSERT INTO ocr (image_id, text, confidence, x1, y1, x2, y2)"
                " VALUES (?,?,?,?,?,?,?)",
                [(image_id, txt, round(float(conf), 3),
                  min(pt[0] for pt in b), min(pt[1] for pt in b),
                  max(pt[0] for pt in b), max(pt[1] for pt in b))
                 for b, txt, conf in res])
        n += 1
        if on_progress:
            on_progress(f"ocr: {n} frames")
    conn.commit()
    return n


def ensure_federated_epic(vid, on_progress=None):
    """Build (or return) the federated DB for an EPIC video."""
    os.makedirs(FED, exist_ok=True)
    out = fed_path(vid)
    if os.path.exists(out):
        # idempotent self-heal: fills in extractor passes a previous run lost
        conn = sqlite3.connect(out)
        migrate(conn)
        t_map = {round(r[0]): r[1] for r in conn.execute(
            "SELECT fr.t_sec, fr.image_id FROM frames fr "
            "JOIN images im ON im.id = fr.image_id")}
        have = {r[0] for r in conn.execute(
            "SELECT DISTINCT extractor FROM detections")}
        if "yw_food" not in have:
            run_yolo_pass(conn, os.path.join(RUNS, f"{vid}.preview.mp4"),
                          "yw_food", t_map, on_progress)
        if "yw_coco" not in have:
            run_yolo_pass(conn, os.path.join(RUNS, f"{vid}.preview.mp4"),
                          "yw_coco", t_map, on_progress)
        if conn.execute("SELECT COUNT(*) FROM ocr").fetchone()[0] == 0:
            run_ocr(conn, os.path.join(RUNS, f"{vid}.preview.mp4"), t_map,
                    on_progress)
        conn.close()
        return out
    src = os.path.join(RUNS, f"{vid}.worldv3.db")
    preview = os.path.join(RUNS, f"{vid}.preview.mp4")
    if not (os.path.exists(src) and os.path.exists(preview)):
        raise FileNotFoundError(f"{vid}: needs {src} and {preview}")
    shutil.copyfile(src, out)
    conn = sqlite3.connect(out)
    migrate(conn)
    t_map = {round(r[0]): r[1] for r in conn.execute(
        "SELECT fr.t_sec, fr.image_id FROM frames fr "
        "JOIN images im ON im.id = fr.image_id")}
    have = {r[0] for r in conn.execute(
        "SELECT DISTINCT extractor FROM detections")}
    if "yw_food" not in have:
        run_yolo_pass(conn, preview, "yw_food", t_map, on_progress)
    if "yw_coco" not in have:
        run_yolo_pass(conn, preview, "yw_coco", t_map, on_progress)
    if conn.execute("SELECT COUNT(*) FROM ocr").fetchone()[0] == 0:
        run_ocr(conn, preview, t_map, on_progress)
    conn.close()
    return out


def run_adhoc_classes(db_path, classes, on_progress=None):
    """Query-time vocabulary extension: detect exactly these classes on the
    video's frames and tag them extractor='yw_adhoc'. Idempotent per label.
    Returns {class: n_frames_with_detections}."""
    classes = [c for c in dict.fromkeys(classes) if c]
    if not classes:
        return {}
    vid = os.path.basename(db_path).replace(".fdb.sqlite", "")
    preview = os.path.join(RUNS, f"{vid}.preview.mp4")
    if not os.path.exists(preview):
        return {}
    conn = sqlite3.connect(db_path)
    t_map = {round(r[0]): r[1] for r in conn.execute(
        "SELECT fr.t_sec, fr.image_id FROM frames fr "
        "JOIN images im ON im.id = fr.image_id")}
    existing = {r[0] for r in conn.execute(
        "SELECT DISTINCT label FROM detections WHERE extractor='yw_adhoc'")}
    todo = [c for c in classes if c not in existing]
    if todo:
        run_yolo_pass(conn, preview, "yw_adhoc", t_map, on_progress,
                      classes=todo)
    out = {}
    for c in todo:
        n = conn.execute(
            "SELECT COUNT(DISTINCT image_id) FROM detections WHERE "
            "extractor='yw_adhoc' AND label=?", (c,)).fetchone()[0]
        if n:
            out[c] = n
    conn.close()
    return out


def make_preview(source, out_path, fps=3.0, h=448):
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(source),
                    "-vf", f"fps={fps},scale=-2:{h}", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "28", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", "-an",
                    str(out_path)],
                   check=True, capture_output=True)


def build_federated_upload(name, source_path, on_progress=None):
    """Full pipeline for a user-uploaded video. Returns (db_path, preview)."""
    os.makedirs(FED, exist_ok=True)
    os.makedirs(UPLOADS, exist_ok=True)
    key = "up_" + "".join(c if c.isalnum() else "_" for c in name)[:60]
    out = fed_path(key)
    if os.path.exists(out):
        return out, os.path.join(RUNS, f"{key}.preview.mp4")
    conn = init_db(out)
    migrate(conn)
    video_id = insert_video(conn, source_path, 0, 0, 0)
    # sample at 1 fps, run all extractors per frame
    t_map = {}
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {source_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / 1.0)))
    idx = 0
    ocr = get_ocr()
    device = pick_device()
    n = 0
    first_pass_rels = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride != 0:
            idx += 1
            continue
        small = _resize_h(frame, 448)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image_id = insert_image(conn, f"{source_path}#frame={idx}", w, h)
        link_frame(conn, video_id, image_id, idx, idx / fps)
        t_map[idx / fps] = image_id
        for ext in ("yw_kitchen", "yw_food", "yw_coco"):
            model = get_yolo(fresh=True)
            model.set_classes(YOLO_EXTRACTORS[ext]())
            r = model.predict(rgb, conf=CONF, device=device, verbose=False)[0]
            _insert_dets(conn, image_id, [
                {"label": r.names[int(b.cls)],
                 "confidence": round(float(b.conf), 3),
                 "x1": float(b.xyxy[0][0]), "y1": float(b.xyxy[0][1]),
                 "x2": float(b.xyxy[0][2]), "y2": float(b.xyxy[0][3])}
                for b in r.boxes], ext)
        if not first_pass_rels:
            compute_relationships(conn, image_id)
        res, _ = ocr(small)
        if res:
            conn.executemany(
                "INSERT INTO ocr (image_id, text, confidence, x1, y1, x2, y2)"
                " VALUES (?,?,?,?,?,?,?)",
                [(image_id, txt, round(float(conf), 3),
                  min(pt[0] for pt in b), min(pt[1] for pt in b),
                  max(pt[0] for pt in b), max(pt[1] for pt in b))
                 for b, txt, conf in res])
        conn.commit()
        n += 1
        if on_progress and n % 10 == 0:
            on_progress(f"processed {n} frames")
        idx += 1
    cap.release()
    finalize_video(conn, video_id, n)
    conn.close()
    preview = os.path.join(RUNS, f"{key}.preview.mp4")
    try:
        make_preview(source_path, preview)
    except Exception as e:
        print(f"preview failed: {e}")
    if on_progress:
        on_progress("compiling sessions + object instances…")
    try:
        from . import compile as _comp
        _comp.compile_views(out)
    except Exception as e:
        print(f"compile_views failed: {e}")
    try:
        from . import instances as _inst
        _inst.cluster(out, on_progress=on_progress)
        _inst.unload_clip()
    except Exception as e:
        print(f"instance clustering failed: {e}")
    return out, preview


def federated_stats(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = {"extractors": {}, "ocr_rows": conn.execute(
        "SELECT COUNT(*) FROM ocr").fetchone()[0]}
    for ext, n in conn.execute(
            "SELECT extractor, COUNT(*) FROM detections GROUP BY extractor"):
        out["extractors"][ext] = n
    out["frames"] = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    conn.close()
    return out
