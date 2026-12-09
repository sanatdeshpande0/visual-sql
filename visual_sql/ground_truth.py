"""Rung 2: derive eval questions from EPIC-KITCHENS narrations.

Honest framing of what narrations are: a narration segment [start, stop] with
(noun, verb) means the participant interacted with that noun during the
segment. We treat "interacted with" as an upper bound on visibility: the
object is very likely in frame around that window. Windows are widened by
PAD_S seconds each side to absorb sampling at 1 fps and timestamp slop.

Question types (all answered by SQL over the detections DB):
  presence  — "Was there a {noun} between t1 and t2?"   gt: yes/no
  counting  — "How many separate times was {noun} present?" gt: # narration
              segments (proxy; some narrations describe sustained state)
  order     — "Did {noun A} appear before {noun B}?"     gt: narration starts

Every question carries the exact SQL that answers it, so scoring is auditable.
"""
import csv
import random

PAD_S = 3.0
ANNOTATIONS = "data/epic-annotations/EPIC_100_train.csv"

# Discrete-action verbs only, for counting questions (state verbs like
# "hold" would inflate the ground truth).
COUNT_VERBS = {"take", "put", "open", "close", "cut", "pour", "turn-on",
               "turn-off", "wash", "dry", "throw", "move", "add", "remove"}


def load_narrations(video_id, path=ANNOTATIONS):
    """[{noun, verb, start_s, stop_s}] for one video."""
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["video_id"] != video_id:
                continue
            hms = r["start_timestamp"].split(":")
            start = int(hms[0]) * 3600 + int(hms[1]) * 60 + float(hms[2])
            hme = r["stop_timestamp"].split(":")
            stop = int(hme[0]) * 3600 + int(hme[1]) * 60 + float(hme[2])
            rows.append({"noun": r["noun"], "verb": r["verb"],
                         "start_s": start, "stop_s": stop})
    return rows


def _presence_sql(video_id, noun, t1, t2):
    return (
        "SELECT COUNT(*) > 0 FROM detections d "
        "JOIN frames fr ON fr.image_id = d.image_id "
        "WHERE fr.video_id = :vid AND d.label = :noun "
        "AND fr.t_sec BETWEEN :t1 AND :t2",
        {"vid": video_id, "noun": noun, "t1": t1, "t2": t2})


def build_questions(video_id, narrations, answerable_nouns, seed=0, n_presence=16):
    """answerable_nouns: labels the extractor can possibly emit (its vocabulary).

    Questions restricted to that vocabulary are the only fair ones; a detector
    that can't say "tap" can never answer a question about taps.
    """
    rng = random.Random(seed)
    by_noun = {}
    for seg in narrations:
        by_noun.setdefault(seg["noun"], []).append(seg)

    fair_nouns = [n for n in by_noun if n in answerable_nouns]
    questions = []

    # presence: yes-cases from real segments, no-cases from un-narrated nouns
    yes_pool = [seg for n in fair_nouns for seg in by_noun[n]]
    rng.shuffle(yes_pool)
    for seg in yes_pool[: n_presence // 2]:
        t1 = max(0.0, seg["start_s"] - PAD_S)
        t2 = seg["stop_s"] + PAD_S
        sql, params = _presence_sql(video_id, seg["noun"], t1, t2)
        questions.append({
            "type": "presence", "question":
                f"Was there a {seg['noun']} between {t1:.0f}s and {t2:.0f}s?",
            "gt": True, "sql": sql, "params": params,
        })
    absent = sorted(set(answerable_nouns) - set(by_noun))
    rng.shuffle(absent)
    dur = max(s["stop_s"] for s in narrations)
    for noun in absent[: n_presence // 2]:
        t1, t2 = dur * 0.25, dur * 0.75
        sql, params = _presence_sql(video_id, noun, t1, t2)
        questions.append({
            "type": "presence",
            "question": f"Was there a {noun} between {t1:.0f}s and {t2:.0f}s?",
            "gt": False, "sql": sql, "params": params,
        })

    # counting: narration segment count as ground truth (proxy, documented)
    count_nouns = [n for n in fair_nouns
                   if any(s["verb"] in COUNT_VERBS for s in by_noun[n])]
    for noun in sorted(count_nouns, key=lambda k: -len(by_noun[k]))[:6]:
        n_seg = sum(1 for s in by_noun[noun] if s["verb"] in COUNT_VERBS)
        if n_seg == 0:
            continue
        questions.append({
            "type": "counting",
            "question": f"How many separate times was the {noun} present?",
            "gt": n_seg,
            "sql": ("SELECT COUNT(*) FROM ("
                    "SELECT label, MIN(t_sec), MAX(t_sec) FROM ("
                    "SELECT d.label, fr.t_sec FROM detections d "
                    "JOIN frames fr ON fr.image_id = d.image_id "
                    "WHERE fr.video_id = :vid AND d.label = :noun) "
                    "GROUP BY label)"),
            "params": {"vid": video_id, "noun": noun},
            "note": "gt = narration segment count (proxy)",
        })

    # order: first-appearance ordering, gap >= 5s in narration starts
    starts = {n: min(s["start_s"] for s in segs) for n, segs in by_noun.items()
              if n in answerable_nouns}
    pairs = sorted(starts.items(), key=lambda kv: kv[1])
    chosen = []
    if len(pairs) >= 2:  # earliest vs latest is always fair game
        chosen.append((pairs[0], pairs[-1]))
    for (na, ta), (nb, tb) in zip(pairs, pairs[1:]):
        if tb - ta >= 5:
            chosen.append(((na, ta), (nb, tb)))
    for (na, ta), (nb, tb) in chosen:
        questions.append({
            "type": "order",
            "question": f"Did the {na} appear before the {nb}?",
            "gt": True,
            "sql": ("SELECT (SELECT MIN(fr.t_sec) FROM detections d "
                    "JOIN frames fr ON fr.image_id = d.image_id "
                    "WHERE fr.video_id = :vid AND d.label = :na) < "
                    "(SELECT MIN(fr.t_sec) FROM detections d "
                    "JOIN frames fr ON fr.image_id = d.image_id "
                    "WHERE fr.video_id = :vid AND d.label = :nb)"),
            "params": {"vid": video_id, "na": na, "nb": nb},
        })

    return questions


def score_questions(conn, questions):
    """Returns (results list, per-type accuracy dict)."""
    results = []
    for q in questions:
        got = conn.execute(q["sql"], q["params"]).fetchone()[0]
        if q["type"] in ("presence", "order"):
            correct = bool(got) == q["gt"]
        else:  # counting: exact match on the proxy
            correct = int(got) == q["gt"]
        results.append({**q, "answer": got, "correct": correct})
    by_type = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r["correct"])
    acc = {t: {"n": len(v), "acc": round(sum(v) / len(v), 3)}
           for t, v in by_type.items()}
    return results, acc
