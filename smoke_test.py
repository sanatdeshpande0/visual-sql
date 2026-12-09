"""Smoke test for the Visual SQL pipeline — no YOLO needed.

Feeds hand-made detections through db + parser and checks the answers.
Run: python smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visual_sql import db as vdb
from visual_sql import parser as vparser

# scene: person left of dog; laptop above table; cup near laptop
DETS = [
    {"label": "person", "confidence": 0.9, "x1": 50, "y1": 100, "x2": 120, "y2": 300},
    {"label": "dog", "confidence": 0.85, "x1": 300, "y1": 200, "x2": 400, "y2": 300},
    {"label": "dining table", "confidence": 0.8, "x1": 180, "y1": 250, "x2": 460, "y2": 350},
    {"label": "laptop", "confidence": 0.75, "x1": 300, "y1": 180, "x2": 420, "y2": 240},
    {"label": "cup", "confidence": 0.7, "x1": 430, "y1": 190, "x2": 460, "y2": 230},
]

conn = vdb.init_db(":memory:")
image_id = vdb.insert_image(conn, "fake.png", 640, 480)
vdb.insert_detections(conn, image_id, DETS)
vdb.compute_relationships(conn, image_id)

CASES = [
    ("How many people are in the image?", lambda r: r[0][0] == 1),
    ("How many animals are there?", lambda r: r[0][0] == 1),          # just the dog
    ("Is there a dog?", lambda r: r[0][0] == "yes"),
    ("Is there a car?", lambda r: r[0][0] == "no"),
    ("What is the biggest object?", lambda r: r[0][0] == "dining table"),
    ("What is the smallest object?", lambda r: r[0][0] == "cup"),
    ("What is left of the dog?", lambda r: any(row[0] == "person" for row in r)),
    ("What is above the table?", lambda r: any(row[0] == "laptop" for row in r)),
    ("What is near the laptop?", lambda r: any(row[0] == "cup" for row in r)),
    ("List all objects", lambda r: len(r) == 5),
]

fails = 0
for q, check in CASES:
    intent, sql = vparser.parse(q, image_id)
    rows = conn.execute(sql).fetchall()
    ok = check(rows)
    print(("PASS" if ok else "FAIL"), "|", q, "->", rows)
    fails += not ok

for adversarial in ["What color is the car?", "Is the dog happy?", "What brand is the laptop?"]:
    try:
        vparser.parse(adversarial, image_id)
        print("FAIL |", adversarial, "-> should have been UNANSWERABLE")
        fails += 1
    except vparser.Unanswerable as e:
        print("PASS |", adversarial, "-> UNANSWERABLE:", e.reason[:60], "...")

print("\n%d failures" % fails)
sys.exit(1 if fails else 0)
