"""Compare search with and without tags on questions with known answers."""

from hold_my_context.notes import Note
from hold_my_context.search import search


def rank(notes: list[Note], case: dict, index: dict | None) -> int | None:
    """Position (1 to 5) of the first acceptable note, or None."""
    for place, hit in enumerate(search(notes, case["question"], index), 1):
        if hit.path in case["expect"]:
            return place
    return None


def compare(notes: list[Note], index: dict, cases: list[dict]) -> str:
    known = {n.path for n in notes}
    for case in cases:
        if not set(case["expect"]) <= known:
            raise ValueError(f"question expects a note that is not in the folder: {case['question']}")
    rows = [(c["question"], rank(notes, c, None), rank(notes, c, index)) for c in cases]
    lines = [f"{'plain':>5} {'tags':>5}  question   (place of the right note in the top 5, - = missed)"]
    lines += [f"{a or '-':>5} {b or '-':>5}  {q}" for q, a, b in rows]
    for label, column in (("without tags", 1), ("with tags", 2)):
        places = [row[column] for row in rows]
        lines.append(
            f"{label:>12}: first place {sum(p == 1 for p in places)}/{len(rows)}, "
            f"top 5 {sum(p is not None for p in places)}/{len(rows)}"
        )
    return "\n".join(lines)
