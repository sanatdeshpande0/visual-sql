"""Deterministic natural-language -> SQL translator for the Visual SQL demo.

The demo's default mode deliberately uses a transparent template parser rather
than an LLM: every generated query is auditable, hosting needs no API key, and
the boundary of answerable questions is explicit — which is the point of the
project. An optional LLM mode (OpenAI-compatible endpoint) can be enabled with
environment variables; see app.py.
"""
import re

COCO_LABELS = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
}

CATEGORY_SETS = {
    "animal": ["dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "vehicle": ["car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "train"],
    "food": ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
    "furniture": ["chair", "couch", "bed", "dining table", "toilet", "bench"],
    "electronics": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "refrigerator"],
}

SYNONYMS = {
    "people": "person", "persons": "person", "man": "person", "woman": "person",
    "child": "person", "kid": "person", "baby": "person",
    "couch": "couch", "sofa": "couch", "table": "dining table", "tv": "tv",
    "television": "tv", "phone": "cell phone", "computer": "laptop",
    "bike": "bicycle", "motorbike": "motorcycle", "plane": "airplane",
    "teddy": "teddy bear", "plant": "potted plant",
}

SPATIAL = {
    "left of": "left_of", "to the left of": "left_of",
    "right of": "right_of", "to the right of": "right_of",
    "above": "above", "over": "above", "on top of": "above",
    "below": "below", "under": "below", "beneath": "below",
    "near": "near", "next to": "near", "beside": "near", "close to": "near",
}


class Unanswerable(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _resolve_object(word):
    """Map a noun from the question to COCO label(s)."""
    word = word.strip().lower()
    candidates = [word]
    if word.endswith("es"):
        candidates.append(word[:-2])
    if word.endswith("s"):
        candidates.append(word[:-1])
    for w in candidates:
        if w in SYNONYMS:
            return [SYNONYMS[w]]
        if w in CATEGORY_SETS:
            return list(CATEGORY_SETS[w])
        if w in COCO_LABELS:
            return [w]
    raise Unanswerable(
        f"'{word}' is not something the detector can recognize. "
        "The pipeline can only answer questions about the 80 COCO object classes "
        "(people, animals, vehicles, furniture, food, electronics...)."
    )


def _in_clause(labels):
    return ", ".join(f"'{l}'" for l in labels)


def parse(question, image_id):
    """Translate a natural-language question into SQL scoped to one image.

    Returns (intent, sql). Raises Unanswerable with a human reason.
    """
    q = question.strip().lower().rstrip("?.!")
    scope = f"d.image_id = {int(image_id)}"

    m = re.search(r"how many ([a-z ]+?)(?: are| do|$)", q)
    if m:
        labels = _resolve_object(m.group(1))
        sql = (f"SELECT COUNT(*) AS n FROM detections d "
               f"WHERE {scope} AND d.label IN ({_in_clause(labels)})")
        return f"count {labels[0]}{' (+' + str(len(labels) - 1) + ' related classes)' if len(labels) > 1 else ''}", sql

    m = re.search(r"(?:is|are) there (?:a|an|any)?\s*([a-z ]+)$", q)
    if m:
        labels = _resolve_object(m.group(1))
        sql = (f"SELECT CASE WHEN COUNT(*) > 0 THEN 'yes' ELSE 'no' END AS answer "
               f"FROM detections d WHERE {scope} AND d.label IN ({_in_clause(labels)})")
        return f"presence of {labels[0]}", sql

    if re.search(r"\b(biggest|largest)\b", q):
        sql = (f"SELECT d.label, d.area FROM detections d "
               f"WHERE {scope} ORDER BY d.area DESC LIMIT 1")
        return "largest object by bounding-box area", sql

    if re.search(r"\b(smallest)\b", q):
        sql = (f"SELECT d.label, d.area FROM detections d "
               f"WHERE {scope} ORDER BY d.area ASC LIMIT 1")
        return "smallest object by bounding-box area", sql

    if re.search(r"\b(list|show|what)\b.*\b(object|thing|item)", q) or q in ("what is in the image", "what's in the image", "what is in this image"):
        sql = (f"SELECT d.label, d.confidence FROM detections d "
               f"WHERE {scope} ORDER BY d.confidence DESC")
        return "list detections by confidence", sql

    for phrase, rel in sorted(SPATIAL.items(), key=lambda kv: -len(kv[0])):
        m = re.search(rf"what is {re.escape(phrase)} (?:the |a |an )?([a-z ]+?)$", q)
        if m:
            labels = _resolve_object(m.group(1))
            sql = (
                f"SELECT DISTINCT d2.label, d2.confidence FROM relationships r "
                f"JOIN detections d1 ON d1.id = r.det1_id "
                f"JOIN detections d2 ON d2.id = r.det2_id "
                f"WHERE r.image_id = {int(image_id)} AND r.rel_type = '{rel}' "
                f"AND d1.label IN ({_in_clause(labels)}) "
                f"ORDER BY d2.confidence DESC"
            )
            return f"objects {rel} the {labels[0]}", sql

    raise Unanswerable(
        "This question needs attributes, actions, or scene context that object "
        "detection alone can't provide (e.g. color, emotion, brand, activity). "
        "Try: counting, presence, biggest/smallest, listing, or spatial relations "
        "like 'what is left of the person?'"
    )
