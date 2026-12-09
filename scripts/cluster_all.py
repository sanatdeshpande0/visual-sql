"""Batch instance clustering for all federated DBs."""
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from visual_sql import instances

FED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "data", "federated")

dbs = sorted(glob.glob(os.path.join(FED, "*.fdb.sqlite")))
for i, db in enumerate(dbs):
    vid = os.path.basename(db).replace(".fdb.sqlite", "")
    t0 = time.time()
    try:
        n = instances.cluster(db)
        print(f"[{i+1}/{len(dbs)}] {vid}: {n} objects ({time.time()-t0:.0f}s)",
              flush=True)
    except Exception as e:
        print(f"[{i+1}/{len(dbs)}] {vid}: FAILED {e}", flush=True)
    instances.unload_clip()  # keep MPS memory bounded
print("DONE", flush=True)
