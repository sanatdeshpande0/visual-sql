# Visual SQL: How Far Can You Get Querying Images Without a Vision-Language Model?

*[Personal framing: why I built this — e.g. skepticism about throwing VLMs at
everything, curiosity about where structured pipelines still win, wanting to
map the actual boundary rather than assume it.]*

**TL;DR** — I built a pipeline that answers natural-language questions about
images using **zero learned language or vision-language understanding**: YOLOv8n
object detection → a SQLite database → SQL queries. The interesting part isn't
what it answers — it's how sharply the boundary of the answerable reveals
itself, and how much more honest a system becomes when every answer comes with
the exact query that produced it.

## The pipeline

```
image → YOLOv8n (CPU) → detections table → spatial-relationships table
      → question → SQL → answer
```

Three tables: `images`, `detections` (label, confidence, box, centroid, area),
and `relationships` — every ordered pair of detected objects tagged with
`left_of`, `right_of`, `above`, `below`, `near`, with direction-correct
inverses stored so queries can treat either object as the reference. ("Near" is
a fraction of the image diagonal, so it survives resolution changes.)

A question like *"what is left of the person?"* becomes:

```sql
SELECT DISTINCT d2.label, d2.confidence
FROM relationships r
JOIN detections d1 ON d1.id = r.det1_id
JOIN detections d2 ON d2.id = r.det2_id
WHERE r.rel_type = 'left_of' AND d1.label IN ('person')
```

The demo UI always shows the matched intent and the generated SQL next to the
answer. Auditability is a feature: when the system is wrong, you can see
whether the detector, the schema, or the translator failed.

## What works

Counting ("how many animals are there?" — category sets map to label lists),
presence checks, biggest/smallest by box area, listing, and spatial relations
over the 80 COCO classes plus a synonym layer (people→person, sofa→couch,
tv→television). On ordinary indoor/street photos, this covers a surprising
share of casual questions.

## What's refused — by design

The system answers "unanswerable," with a reason, for anything requiring:

- **Attributes** — "what color is the car?" (detection has no color channel)
- **Actions and relations-to-self** — "what is the person doing?"
- **Scene context** — "is this indoors?", "is the room messy?"
- **World knowledge** — "what brand is the laptop?", "can I charge my phone here?"

A hallucinating system answers these confidently and is sometimes right. This
one abstains every time, and says why. I consider that the better demo of
understanding where a technique's ground ends. *[Personal note: the abstention
design — why honest refusal was the point for me.]*

## Failure modes I actually hit

- **Detection recall bounds everything.** The query layer can only reason about
  what YOLOv8n sees. Small, occluded, or unusual-viewpoint objects are simply
  not in the database; "is there a backpack?" is a question about YOLO's recall,
  not about SQL.
- **Cartoon images are invisible.** Early sample images were synthetic flat-color
  rectangles labeled "dog." YOLO detected nothing — a reminder that the whole
  stack presumes photorealistic input. The bundled samples are now real COCO
  val2017 photos.
- **Directionality bugs are silent.** Storing spatial pairs without inverting
  the relation ("left_of" vs "right_of") returned plausible-but-wrong answers.
  It only surfaced because the regression suite checks *which* objects come back,
  not just whether any do. `smoke_test.py` now has 13 cases including spatial
  direction checks.

## Design choice: templates, not an LLM

The original experiment plan called for LLM-generated SQL. The demo deliberately
ships a transparent template parser instead: hosting needs no API key, every
translation is deterministic and inspectable, and the answer-boundary is a
property of the schema rather than of a model's mood. The LLM variant remains a
natural extension — swap `parser.py` for an LLM call against the same schema and
measure the success rate on the same question suite, which is the experiment the
plan actually proposed. *[Personal note: whether/when I plan to run the LLM
comparison.]*

## Where this goes next

Ground-truth comparison against COCO annotations (how much of the gap is
detector error vs. schema expressivity), a proper adversarial question suite
with logged abstention rates, and compositional queries ("how many objects are
left of something that is near the couch?") to find where the relational
algebra breaks down.

---

*Colophon: the system design, experiment plan, and analysis are the author's.
Implementation was assisted by AI coding agents under the author's direction;
the regression tests and the failure-mode notes above come from the author's
own runs. The author takes responsibility for all claims.*
