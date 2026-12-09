"""Tier-1 compiler: derived views on top of raw detection logs.

The text-to-SQL model has an easier job if the raw per-frame detection log
is pre-compiled into session-level views:

- presence_windows(label, extractor, t_enter, t_exit, n_frames):
  consecutive sightings (gap <= GAP_TOL_S) of a label merged into one
  presence session. "Was the knife on the counter?" -> look for a window.
- cooccurrence(label_a, label_b, shared_frames): pairs of labels seen in
  the same frame >= MIN_SHARED times. "is x next to y" rung.

These are plain tables (not SQLite views) so the LLM sees them in the
schema digest and queries them like any other table. Rebuilt idempotently
after any new detections land.
"""
import sqlite3

GAP_TOL_S = 3.0     # silence longer than this ends a presence session
MIN_SHARED = 3      # min co-observed frames for a cooccurrence pair
COOC_CAP = 500      # max cooccurrence rows kept


def compile_views(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS presence_windows (
        label TEXT NOT NULL, extractor TEXT NOT NULL,
        t_enter REAL, t_exit REAL, n_frames INTEGER)""")
    conn.execute("DELETE FROM presence_windows")
    rows = conn.execute(
        "SELECT DISTINCT d.label, d.extractor FROM detections d").fetchall()
    for label, extractor in rows:
        times = [r[0] for r in conn.execute(
            "SELECT fr.t_sec FROM detections d "
            "JOIN frames fr ON fr.image_id = d.image_id "
            "WHERE d.label = ? AND d.extractor = ? ORDER BY fr.t_sec",
            (label, extractor)).fetchall()]
        if not times:
            continue
        start = prev = times[0]
        n = 1
        sessions = []
        for t in times[1:]:
            if t - prev > GAP_TOL_S:
                sessions.append((label, extractor, start, prev, n))
                start, n = t, 0
            prev, n = t, n + 1
        sessions.append((label, extractor, start, prev, n))
        conn.executemany(
            "INSERT INTO presence_windows VALUES (?,?,?,?,?)", sessions)

    conn.execute("""CREATE TABLE IF NOT EXISTS cooccurrence (
        label_a TEXT NOT NULL, label_b TEXT NOT NULL,
        shared_frames INTEGER NOT NULL)""")
    conn.execute("DELETE FROM cooccurrence")
    conn.execute(
        "INSERT INTO cooccurrence "
        "SELECT a.label, b.label, COUNT(*) FROM detections a "
        "JOIN detections b ON a.image_id = b.image_id AND a.label < b.label "
        "GROUP BY a.label, b.label HAVING COUNT(*) >= ? "
        "ORDER BY 3 DESC LIMIT ?", (MIN_SHARED, COOC_CAP))
    conn.commit()
    n_pw = conn.execute("SELECT COUNT(*) FROM presence_windows").fetchone()[0]
    n_co = conn.execute("SELECT COUNT(*) FROM cooccurrence").fetchone()[0]
    conn.close()
    return {"presence_windows": n_pw, "cooccurrence": n_co}
