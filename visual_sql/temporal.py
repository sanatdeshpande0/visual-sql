"""Temporal queries over per-frame detections — pure SQL, no tracking.

Semantics: LABEL-level presence. "knife near onion at t" means some knife
detection and some onion detection co-occur in frame t. Instance identity
across frames is deliberately not modeled here; that's a rung-4 problem and
the biggest expected accuracy bottleneck.
"""
import sqlite3

# Gaps longer than this (seconds between sampled frames carrying the label)
# split one presence window into two.
DEFAULT_GAP_S = 2.0


def first_appearances(conn: sqlite3.Connection, video_id: int):
    """label -> first t_sec the label was detected."""
    return dict(conn.execute(
        """SELECT d.label, MIN(fr.t_sec)
           FROM detections d
           JOIN frames fr ON fr.image_id = d.image_id
           WHERE fr.video_id = ?
           GROUP BY d.label""",
        (video_id,),
    ).fetchall())


def presence_windows(conn: sqlite3.Connection, video_id: int, gap_s: float = DEFAULT_GAP_S):
    """Contiguous presence runs per label: (label, t_start, t_end, n_frames)."""
    return conn.execute(
        """WITH ordered AS (
             SELECT d.label, fr.t_sec,
                    LAG(fr.t_sec) OVER (PARTITION BY d.label ORDER BY fr.t_sec) AS prev_t
             FROM detections d
             JOIN frames fr ON fr.image_id = d.image_id
             WHERE fr.video_id = ?
           ),
           marked AS (
             SELECT label, t_sec,
                    CASE WHEN prev_t IS NULL OR t_sec - prev_t > ? THEN 1 ELSE 0 END AS new_seg
             FROM ordered
           ),
           grp AS (
             SELECT label, t_sec,
                    SUM(new_seg) OVER (PARTITION BY label ORDER BY t_sec) AS g
             FROM marked
           )
           SELECT label, MIN(t_sec), MAX(t_sec), COUNT(*)
           FROM grp GROUP BY label, g
           ORDER BY 2""",
        (video_id, gap_s),
    ).fetchall()


def enters_exits(conn: sqlite3.Connection, video_id: int, gap_s: float = DEFAULT_GAP_S):
    """Derive (label, 'enter'|'exit', t_sec) events from presence windows."""
    windows = presence_windows(conn, video_id, gap_s)
    events = []
    for label, t_start, t_end, _n in windows:
        events.append((label, "enter", t_start))
        events.append((label, "exit", t_end))
    return sorted(events, key=lambda e: (e[2], e[1] != "enter"))
