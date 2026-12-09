"""Batch-build federated DBs for all EPIC videos missing one."""
import glob
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from visual_sql.federated import (ensure_federated_epic, fed_path,
                                  federated_stats)

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "runs")


def done(v):
    p = fed_path(v)
    if not os.path.exists(p):
        return False
    try:
        s = federated_stats(p)
        return len(s["extractors"]) >= 3 and s["ocr_rows"] > 0
    except Exception:
        return False


def main():
    dbs = sorted(glob.glob(os.path.join(RUNS, "*.worldv3.db")))
    vids = [os.path.basename(p).split(".")[0] for p in dbs]
    todo = [v for v in vids if not done(v)]
    print(f"{len(vids)} videos, {len(todo)} federated DBs to build", flush=True)
    for i, v in enumerate(todo, 1):
        try:
            ensure_federated_epic(v)
            s = federated_stats(fed_path(v))
            print(f"[{i}/{len(todo)}] {v} ok {s['extractors']} "
                  f"ocr={s['ocr_rows']}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {v} FAILED: {e}", flush=True)
            traceback.print_exc()
    print("batch done", flush=True)


if __name__ == "__main__":
    main()
