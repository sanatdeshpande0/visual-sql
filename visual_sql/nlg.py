"""Template-based natural-language summaries of SQL results.

The text-to-SQL layer produces rows; this module turns the common result
*shapes* into a plain-English sentence so the chat reads like an answer,
not a table dump. Deliberately deterministic — no second LLM in the loop.
"""
import re

_TIME_COL = re.compile(r"^(t_sec|t_enter|t_exit|t_first|t_last|start|stop|time)$")


def _fmt_t(v):
    try:
        return f"{float(v):.0f}s"
    except (TypeError, ValueError):
        return str(v)


def summarize(question, columns, rows, template_kind=None):
    """Return an NL sentence for a result set, or None if no good fit."""
    if not columns or not rows:
        return None
    q = question.lower().strip()
    ncol = len(columns)

    # --- rescue: interaction listing ------------------------------------
    if template_kind == "interaction" and ncol >= 2:
        items = ", ".join(f"{r[0]} ({r[1]}×)" for r in rows[:8])
        m = re.search(r"(\d+)\s*(?:s|sec|seconds?)", q)
        t = m.group(1) + "s" if m else "that moment"
        return f"Around {t}, the person is working with: {items}."

    # --- rescue: text listing --------------------------------------------
    if template_kind == "text":
        items = ", ".join(f"“{r[0]}”" for r in rows[:10])
        more = f" (and {len(rows) - 10} more)" if len(rows) > 10 else ""
        return f"Text visible in the scene: {items}{more}."

    # --- label + count listings ------------------------------------------
    if ncol >= 2 and columns[0].lower() in ("label", "text") and \
            all(isinstance(r[1], (int, float)) for r in rows):
        items = ", ".join(f"{r[0]} ({int(r[1])})" for r in rows[:8])
        more = ", …" if len(rows) > 8 else ""
        head = "Top:" if ("top" in q or "most" in q) else "Breakdown:"
        return f"{head} {items}{more}."

    # --- single-cell count ---------------------------------------------
    if ncol == 1 and len(rows) == 1:
        val = rows[0][0]
        col = columns[0].lower()
        if isinstance(val, (int, float)) and re.search(
                r"count|how many|number", col + " " + q):
            n = int(val)
            thing = _thing_from_question(q)
            if "how many" in q or "count" in col:
                if n == 0:
                    return f"No {thing} were detected in this video."
                return (f"{n} distinct {thing} "
                        f"{'is' if n == 1 else 'are'} visible in the video."
                        if n < 10 else
                        f"{n} distinct {thing} appear across the video.")
            return f"The count is {n}."

    # --- list of time points / windows ---------------------------------
    time_cols = [i for i, c in enumerate(columns) if _TIME_COL.match(c.lower())]
    if time_cols and len(rows) <= 8:
        times = [_fmt_t(r[time_cols[0]]) for r in rows]
        thing = _thing_from_question(q)
        kind = "presence window" if "enter" in " ".join(columns).lower() \
            or "exit" in " ".join(columns).lower() else "time"
        joined = ", ".join(times)
        return (f"{thing.capitalize()} is visible at {joined} "
                f"({len(rows)} {kind}{'s' if len(rows) > 1 else ''})."
                if kind == "time" else
                f"{thing.capitalize()} has {len(rows)} presence "
                f"window{'s' if len(rows) > 1 else ''}: {joined}.")
    if time_cols:
        thing = _thing_from_question(q)
        return (f"{thing.capitalize()} shows up in {len(rows)} frames/"
                f"moments — first at {_fmt_t(rows[0][time_cols[0]])}, "
                f"last at {_fmt_t(rows[-1][time_cols[-1]]) if len(time_cols) > 1 else _fmt_t(rows[-1][time_cols[0]])}.")

    # --- text list (OCR) ------------------------------------------------
    if ncol >= 1 and ("ocr" in q or "text" in q or "word" in q) and \
            all(len(r) >= 1 and isinstance(r[0], str) for r in rows):
        items = ", ".join(f"“{r[0]}”" for r in rows[:8])
        more = f" (and {len(rows) - 8} more)" if len(rows) > 8 else ""
        return f"Text visible in the scene: {items}{more}."

    # --- generic listing -------------------------------------------------
    if len(rows) <= 5 and ncol <= 3:
        bits = []
        for r in rows:
            bits.append(" / ".join(str(x) for x in r))
        return "Results: " + "; ".join(bits) + "."
    return (f"Found {len(rows)} matching rows "
            f"({'showing up to 15 below'}).")


def _thing_from_question(q):
    m = re.search(r"how many ([a-z :]+?)(?:\s+are|\s+is|\s+was|\s+were|"
                  r"\s+can|\s+appear|\s+do|\s+does|\s+in|\s+\?|$)", q)
    if m:
        return m.group(1).strip()
    m = re.search(r"(?:when|while) (?:is|was) (?:the )?([a-z :]+?)(?:\s|"
                  r"\?|$)", q)
    if m:
        return m.group(1).strip()
    for stop in ("the video", "in the", "visible", "scene"):
        q = q.replace(stop, " ")
    m = re.search(r"([a-z][a-z :]{2,30})", q)
    return (m.group(1).strip() if m else "matches")
