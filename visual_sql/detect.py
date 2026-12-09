"""YOLOv8n wrapper — runs on CPU, returns plain dicts."""
from ultralytics import YOLO

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO("yolov8n.pt")  # auto-downloads ~6 MB on first run
    return _model


def detect(image_path, conf_thresh=0.35):
    """Return (detections, names) for an image file."""
    model = get_model()
    results = model(image_path, conf=conf_thresh, device="cpu", verbose=False)
    r = results[0]
    detections = []
    for box in r.boxes:
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        detections.append({
            "label": r.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return detections
