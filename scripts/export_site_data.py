"""Export site-ready DBs for the static demo (docs/data/).

Copies the full federated DB, adds per-extractor object identity
(objects_x) so the site can toggle extractors consistently, then strips
the heavy reclustering-only tables (embeddings) and vacuums.
"""
import os
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from visual_sql import instances

VIDEOS = ["P02_111", "P01_107", "P03_114"]
FED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "data", "federated")
RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "..", "data", "runs")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "docs", "data")

os.makedirs(OUT, exist_ok=True)
for v in VIDEOS:
    src = os.path.join(FED, f"{v}.fdb.sqlite")
    dst = os.path.join(OUT, f"{v}.sqlite")
    shutil.copyfile(src, dst)
    for ext in ("yw_kitchen", "yw_food", "yw_coco"):
        instances.cluster(dst, extractor=ext)
    conn = sqlite3.connect(dst)
    conn.execute("DROP TABLE IF EXISTS embeddings")
    conn.execute("DROP TABLE IF EXISTS instance_meta")
    conn.execute("VACUUM")
    conn.close()
    shutil.copyfile(os.path.join(RUNS, f"{v}.preview.mp4"),
                    os.path.join(OUT, f"{v}.mp4"))
    print(v, os.path.getsize(dst) // 1024, "KiB", flush=True)
instances.unload_clip()
print("EXPORT DONE")
