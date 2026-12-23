"""Compare the ways to search on questions with known answers."""

from pathlib import Path

from hold_my_context.notes import Note
from hold_my_context.search import search, tfidf
from hold_my_context.sqlite_search import sqlite_search

DEPTH = 20  # how far down the list still counts as "kept by the pre-screen"


def compare(
    notes: list[Note],
    index: dict,
    cases: list[dict],
    folder: Path | None = None,
    home: Path | None = None,
) -> str:
    known = {n.path for n in notes}
    for case in cases:
        if not set(case["expect"]) <= known:
            raise ValueError(f"question expects a note that is not in the folder: {case['question']}")

    def sqlite(notes: list[Note], question: str, tags: dict | None, limit: int):
        return sqlite_search(notes, question, tags, limit, folder=folder, home=home)

    ways = {"plain": (search, None), "tfidf": (tfidf, None), "sqlite": (sqlite, None)}
    if index["notes"]:
        ways |= {"tags": (search, index), "tags+tfidf": (tfidf, index), "tags+sqlite": (sqlite, index)}

    places: dict[str, list[int | None]] = {}
    for name, (find, tags) in ways.items():
        places[name] = []
        for case in cases:
            hits = find(notes, case["question"], tags, DEPTH)
            found = (i for i, hit in enumerate(hits, 1) if hit.path in case["expect"])
            places[name].append(next(found, None))

    lines = [f"Place of the first right note, - = not in the top {DEPTH}", ""]
    lines.append(" ".join(f"{name:>12}" for name in ways) + "  question")
    for i, case in enumerate(cases):
        lines.append(" ".join(f"{places[name][i] or '-':>12}" for name in ways) + f"  {case['question']}")
    lines.append("")
    for name, column in places.items():
        first, five, deep = (sum(p is not None and p <= n for p in column) for n in (1, 5, DEPTH))
        lines.append(f"{name:>12}: first {first}, top 5 {five}, top {DEPTH} {deep}, of {len(cases)}")
    return "\n".join(lines)
