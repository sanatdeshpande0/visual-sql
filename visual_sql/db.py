"""SQLite schema + ingestion for Visual SQL.

Schema mirrors the original experiment playbook: one row per image, one row
per detection, and a precomputed pairwise spatial-relationships table.
"""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    width INTEGER,
    height INTEGER
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    cx REAL, cy REAL,
    area REAL,
    FOREIGN KEY (image_id) REFERENCES images(id)
);

CREATE TABLE IF NOT EXISTS relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    det1_id INTEGER NOT NULL,
    det2_id INTEGER NOT NULL,
    rel_type TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES images(id),
    FOREIGN KEY (det1_id) REFERENCES detections(id),
    FOREIGN KEY (det2_id) REFERENCES detections(id)
);

-- Video extension (rung 1): a sampled frame is just an images row, so
-- detections/relationships logic is reused unchanged. frames maps frames to
-- videos and carries the timestamp. NOTE: label-level presence only —
-- instance tracking across frames is deliberately deferred (rung 4 problem).
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    n_sampled INTEGER
);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    image_id INTEGER NOT NULL,
    frame_idx INTEGER NOT NULL,
    t_sec REAL NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos(id),
    FOREIGN KEY (image_id) REFERENCES images(id)
);

CREATE INDEX IF NOT EXISTS idx_frames_video ON frames(video_id, t_sec);
CREATE INDEX IF NOT EXISTS idx_det_image ON detections(image_id);
"""

# "near" threshold as a fraction of the image diagonal (scales with resolution)
NEAR_FRAC = 0.25


def init_db(db_path=":memory:"):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.executescript(SCHEMA)
    return conn


def insert_image(conn, path, width, height):
    cur = conn.execute(
        "INSERT INTO images (path, width, height) VALUES (?, ?, ?)",
        (str(path), width, height),
    )
    conn.commit()
    return cur.lastrowid


def insert_detections(conn, image_id, detections):
    """detections: list of dicts with label, confidence, x1, y1, x2, y2."""
    rows = []
    for d in detections:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        rows.append((
            image_id, d["label"], d["confidence"], x1, y1, x2, y2,
            (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * (y2 - y1),
        ))
    conn.executemany(
        """INSERT INTO detections
           (image_id, label, confidence, x1, y1, x2, y2, cx, cy, area)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def insert_video(conn, path, fps, width, height):
    cur = conn.execute(
        "INSERT INTO videos (path, fps, width, height) VALUES (?, ?, ?, ?)",
        (str(path), fps, width, height),
    )
    conn.commit()
    return cur.lastrowid


def link_frame(conn, video_id, image_id, frame_idx, t_sec):
    conn.execute(
        "INSERT INTO frames (video_id, image_id, frame_idx, t_sec) VALUES (?, ?, ?, ?)",
        (video_id, image_id, frame_idx, t_sec),
    )


def finalize_video(conn, video_id, n_sampled):
    conn.execute("UPDATE videos SET n_sampled = ? WHERE id = ?", (n_sampled, video_id))
    conn.commit()


def compute_relationships(conn, image_id):
    """Populate pairwise spatial relations for one image."""
    img = conn.execute("SELECT width, height FROM images WHERE id = ?", (image_id,)).fetchone()
    diag = (img[0] ** 2 + img[1] ** 2) ** 0.5
    near_thresh = NEAR_FRAC * diag

    dets = conn.execute(
        "SELECT id, label, cx, cy FROM detections WHERE image_id = ?", (image_id,)
    ).fetchall()

    INVERSE = {"left_of": "right_of", "right_of": "left_of",
               "above": "below", "below": "above", "near": "near"}
    relations = []
    for i, (id1, _l1, cx1, cy1) in enumerate(dets):
        for id2, _l2, cx2, cy2 in dets[i + 1:]:
            rels = []
            if cx2 < cx1 - 10:
                rels.append("left_of")
            if cx2 > cx1 + 10:
                rels.append("right_of")
            if cy2 < cy1 - 10:
                rels.append("above")
            if cy2 > cy1 + 10:
                rels.append("below")
            if abs(cx1 - cx2) < near_thresh and abs(cy1 - cy2) < near_thresh:
                rels.append("near")
            # rel describes det2 relative to det1; store both directions so
            # queries can treat either object as the reference
            for rel in rels:
                relations.append((image_id, id1, id2, rel))
                relations.append((image_id, id2, id1, INVERSE[rel]))

    conn.executemany(
        "INSERT INTO relationships (image_id, det1_id, det2_id, rel_type) VALUES (?, ?, ?, ?)",
        relations,
    )
    conn.commit()
    return len(dets)
