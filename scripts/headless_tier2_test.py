"""Headless test of the full Tier-1+Tier-2 query path (no Gradio)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from visual_sql import query, text2sql

FED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "data", "federated")

QUESTIONS = [
    ("P02_111", "how many distinct cups are in the video?"),
    ("P02_111", "when is the pan:dust visible? give the presence windows"),
    ("P01_107", "how many bottles are there?"),
]

for vid, q in QUESTIONS:
    db = os.path.join(FED, f"{vid}.fdb.sqlite")
    t0 = time.time()
    res, note = query.smart_answer(db, q)
    print(f"\n=== {vid}: {q} ({time.time()-t0:.0f}s)")
    if note:
        print(f"  note: {note}")
    if res.get("ok"):
        print("  sql:", " ".join(res["sql"].split())[:300])
        for r in res["rows"][:8]:
            print("   ", r)
    else:
        print("  ERROR:", res.get("error"))
        print("  sql:", res.get("sql"))
text2sql.unload_model()
print("\nTEST DONE")
