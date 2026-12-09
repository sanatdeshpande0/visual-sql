"""Video → sampled frames → detections → SQLite (rung 1 extraction).

Designed for an 8 GB M1 Air: batch-1 inference, frames resized to
target_h before detection, sampled at sample_fps (default 1 fps). Boxes are
stored in RESIZED coordinates and images rows carry resized width/height, so
relationship geometry stays consistent.
"""
import cv2
import torch
from ultralytics import YOLO

from .db import (
    compute_relationships,
    finalize_video,
    insert_detections,
    insert_image,
    insert_video,
    link_frame,
)

_model = None


def get_model(weights="yolov8n.pt"):
    global _model
    if _model is None or getattr(_model, "ckpt_path", None) != weights:
        _model = YOLO(weights)
        _model.ckpt_path = weights
    return _model


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _resize_h(frame, target_h):
    h, w = frame.shape[:2]
    if h == target_h:
        return frame
    new_w = int(w * target_h / h)
    return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_LINEAR)


def extract_video(conn, video_path, weights="yolov8n.pt", sample_fps=1.0,
                  target_h=448, conf=0.35, device=None, on_progress=None,
                  model=None):
    """Sample frames, detect, store. Returns (video_id, stats dict).

    Pass a pre-built (and e.g. set_classes-configured) model via `model` to
    override the cached weights model.
    """
    device = device or pick_device()
    model = model or get_model(weights)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    stride = max(1, int(round(fps / sample_fps)))
    video_id = insert_video(conn, video_path, fps, 0, 0)

    n_sampled = n_detections = 0
    idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if idx % stride != 0:
            idx += 1
            continue
        small = _resize_h(frame_bgr, target_h)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        r = model.predict(rgb, conf=conf, device=device, verbose=False)[0]
        detections = [{
            "label": r.names[int(b.cls)],
            "confidence": round(float(b.conf), 3),
            "x1": float(b.xyxy[0][0]), "y1": float(b.xyxy[0][1]),
            "x2": float(b.xyxy[0][2]), "y2": float(b.xyxy[0][3]),
        } for b in r.boxes]
        t_sec = idx / fps
        image_id = insert_image(conn, f"{video_path}#frame={idx}", w, h)
        link_frame(conn, video_id, image_id, idx, t_sec)
        insert_detections(conn, image_id, detections)
        compute_relationships(conn, image_id)
        n_sampled += 1
        n_detections += len(detections)
        if on_progress and n_sampled % 50 == 0:
            on_progress(n_sampled, n_frames_total // stride if n_frames_total else 0)
        idx += 1

    cap.release()
    conn.execute(
        "UPDATE videos SET width = ?, height = ? WHERE id = ?",
        (w if n_sampled else 0, h if n_sampled else 0, video_id),
    )
    finalize_video(conn, video_id, n_sampled)
    stats = {"frames_sampled": n_sampled, "detections": n_detections,
             "stride": stride, "device": device}
    return video_id, stats
