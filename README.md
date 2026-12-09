# Visual SQL

**Live demo → [sanatdeshpande0.github.io/visual-sql](https://sanatdeshpande0.github.io/visual-sql/)**
— three videos, real SQLite artifacts, queries run in your browser via sql.js.

Ask natural-language questions about **videos and images** — the answer is
produced by **SQL executed over a database of machine perception**, not by a
vision-language model. Every answer shows the exact query that produced it, so
the pipeline is fully auditable and the boundary of the answerable is explicit.

> Narrative writeups: [WRITEUP.md](WRITEUP.md) (still-image origin) and
> [WRITEUP-VIDEO.md](../WRITEUP-VIDEO.md) (video + factorized-state line).

## The idea in one picture

```
video ──► frames (1 fps)
          ├─ YOLO-World, kitchen-300 vocab ─┐
          ├─ YOLO-World, food/packaging ────┤  one shared frame id
          ├─ YOLO-World, COCO-generic ──────┤  → federated SQLite schema
          └─ OCR (in-scene text) ───────────┘
                              │
        question ──► local 3B code LLM ──► guarded SELECT ──► answer
```

Each vision model contributes a **partial schema**; the user's question is
translated to SQL over the **union**. A blind spot of one extractor (mugs,
packaging text) can be covered by another — or by prompting YOLO-World with the
missing word on the spot and re-querying. Instance identity (de-duping objects
across re-entries) comes from CLIP appearance embeddings, not motion tracking —
which we falsified on egocentric 1 fps video.

## Rungs of the ladder (all implemented, measured)

| rung | capability | status |
|---|---|---|
| 0 | still-image Visual SQL (13-case smoke test) | ✅ `app.py`, `smoke_test.py` |
| 1–3 | video schema + ground-truth eval vs EPIC narrations | ✅ recall measured per extractor |
| 4 | event anticipation on factorized state (TabPFN vs GBM vs LR) | ✅ predictor class irrelevant; **state factorization is the binding constraint** |
| 4a | tracking-lite (motion) | ❌ falsified — geometry is information-free at 1 fps egocentric |
| 5 | instance identity via CLIP embeddings + greedy clustering | ✅ `objects` table, τ=0.75 measured |
| 5b | Tier-1 views: `presence_windows`, `cooccurrence` | ✅ pre-compiled, text-to-SQL steered onto them |

Full gate-by-gate numbers: [../PLAN.md](../PLAN.md).

## Quickstart (Mac, Apple Silicon)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch (MPS), ultralytics, transformers, mlx-lm, rapidocr, gradio
python app_federated.py           # serves on http://localhost:7100
```

Download a few EPIC-KITCHENS clips (or use your own video via the upload
button), then ask:

- "how many distinct mugs are in the video?" → `SELECT COUNT(*) FROM objects …`
- "when is the pan visible?" → pre-compiled `presence_windows`
- "what text from packaging is visible?" → the OCR schema
- "is the cup next to the bottle?" → `cooccurrence` / spatial relations

The code model (Qwen2.5-Coder-3B, MLX 4-bit) runs locally; YOLO-World and CLIP
run on MPS. No training anywhere in the pipeline — inference only.

## Schema (one SQLite DB per video)

| table | contents |
|---|---|
| `frames` / `images` | sampled seconds, frame paths |
| `detections` | per-extractor boxes: `label, confidence, bbox, cx/cy, extractor, object_id` |
| `objects` | distinct physical objects: `object_id, label, t_first, t_last, n_sightings` |
| `ocr` | in-scene text: `text, confidence, bbox` |
| `presence_windows` | label presence sessions (gaps > 3 s split) |
| `cooccurrence` | label pairs co-observed in ≥ 3 frames |
| `relationships` | spatial relations (`left_of`, `above`, `near`, …) |

## Repo layout

- `app_federated.py` — the demo (upload, picker, chat, GT panel)
- `visual_sql/` — extractors (`federated.py`), instances (`instances.py`),
  derived views (`compile.py`), text-to-SQL (`text2sql.py`), orchestration
  (`query.py`), eval modules
- `scripts/` — one-shot experiment drivers (federated build, clustering
  batch, rung2–rung5a evals)
- `app.py`, `app_video.py` — earlier rungs, kept for reproducibility

## Honest limitations (the point of the project)

- Detection recall bounds everything; conf threshold is the dominant variable.
- Two visually identical objects merge into one instance (τ tradeoff).
- Sub-0.1-confidence junk spawns singleton objects.
- The 3B text-to-SQL model is syntax-reliable but semantically drifty —
  measured, documented, not tuned away.
- Pouring/shaking/putting-inside are invisible dynamics — anticipation on the
  symbolic state plateaus there no matter the predictor (Gates C/D/D2).

## Data

EPIC-KITCHENS-100 (CC BY-NC-SA 4.0) for the ground-truth videos; annotations
from the official train split. Videos/DBs are gitignored — the pipeline
rebuilds them from any video file.
