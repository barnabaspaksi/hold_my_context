"""Local word statistics that steer tagging. No model call.

Connectedness uses plain content-word overlap: words shared by a whole cluster still count.
tf-idf would drop those shared words, so it is used only to pick the distinctive terms of a note.
"""

import heapq
import math
from collections import Counter, defaultdict

from hold_my_context.notes import Note
from hold_my_context.search import words

NEIGHBOURS = 5  # nearest notes used to judge one note; a handful is enough to see a cluster
SPECIFIC = 0.25  # share a quarter of the vocabulary: same field, broad tags will not separate them
GENERAL = 0.10  # little shared vocabulary: unrelated topics, broader tags are fine
MIN_TERMS = 4  # fewer content words than this cannot support a stable overlap
EVIDENCE = 6  # distinctive terms sent with a note; enough to hint, cheap in tokens


def analyse(notes: list[Note]) -> dict:
    """Per-note steering and distinctive terms, from masked note text."""
    bags = [words(note.safe_text) for note in notes]
    sets = [set(bag) for bag in bags]
    spread = Counter(word for bag in sets for word in bag)
    overlaps = neighbour_overlap(sets)
    by_path = {}
    for note, bag, vocab, (overlap, n_near) in zip(notes, bags, sets, overlaps):
        steer, why = steer_note(len(notes), vocab, overlap, n_near)
        by_path[note.path] = {
            "steer": steer,
            "overlap": round(overlap, 3),
            "neighbours": n_near,
            "terms": distinctive(bag, spread, len(notes)),
            "why": why,
        }
    return {
        "notes": len(notes),
        "distinct_terms": len(spread),
        "by_path": by_path,
    }


def neighbour_overlap(sets: list[set[str]]) -> list[tuple[float, int]]:
    """Mean Jaccard overlap with the nearest other notes, using an inverted index."""
    index: dict[str, list[int]] = defaultdict(list)
    for i, vocab in enumerate(sets):
        for word in vocab:
            index[word].append(i)
    n = len(sets)
    sizes = [len(vocab) for vocab in sets]
    k = min(NEIGHBOURS, max(n - 1, 0))
    found = []
    for i, vocab in enumerate(sets):
        shared = [0] * n
        for word in vocab:
            posting = index[word]
            if len(posting) < 2:
                continue
            for j in posting:
                shared[j] += 1
        shared[i] = 0
        sims = [inter / (sizes[i] + sizes[j] - inter) for j, inter in enumerate(shared) if inter]
        top = heapq.nlargest(k, sims) if k else []
        found.append((sum(top) / len(top) if top else 0.0, len(top)))
    return found


def steer_note(n_notes: int, vocab: set[str], overlap: float, n_near: int) -> tuple[str, str]:
    if n_notes <= 1:
        return "general", "only one note, so there is nothing to separate it from"
    if len(vocab) < MIN_TERMS:
        return "general", "too few content words to judge nearby notes"
    if n_near == 0:
        return "general", "no other note shares a content word"
    if overlap >= SPECIFIC:
        return (
            "specific",
            f"nearest notes share {overlap:.0%} of content words, so broad tags would not separate them",
        )
    if overlap <= GENERAL:
        return "general", f"nearest notes share {overlap:.0%} of content words, so broader tags are fine"
    return "mixed", f"nearest notes share {overlap:.0%} of content words"


def distinctive(bag: list[str], spread: Counter, n_notes: int) -> list[str]:
    """Terms that separate this note: high tf-idf, or plain frequency when idf is silent."""
    if not bag:
        return []
    counts = Counter(bag)
    if n_notes <= 1:
        ranked = counts.most_common(EVIDENCE)
        return [word for word, _ in ranked]
    scored = []
    for word, tf in counts.items():
        idf = math.log(n_notes / spread[word]) if spread[word] else 0.0
        scored.append((idf * (1 + math.log(tf)), tf, word))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    picked = [word for weight, _, word in scored if weight > 0][:EVIDENCE]
    if picked:
        return picked
    return [word for word, _ in counts.most_common(EVIDENCE)]


def report(notes: list[Note], path: str | None = None) -> str:
    """Human-readable statistics for the stats command."""
    profile = analyse(notes)
    if not notes:
        return "0 notes"
    lines = [
        f"{profile['notes']} notes, {profile['distinct_terms']} distinct content terms",
        "steer is per note, from overlap with nearest notes (plain counts, grammar words removed)",
        "",
    ]
    counts = Counter(entry["steer"] for entry in profile["by_path"].values())
    for name in ("specific", "mixed", "general"):
        lines.append(f"{counts[name]:>4}  {name}")
    lines.append("")
    rows = profile["by_path"]
    if path:
        if path not in rows:
            raise ValueError(f"no note named {path}")
        rows = {path: rows[path]}
    for name, entry in rows.items():
        terms = ", ".join(entry["terms"]) or "(none)"
        lines.append(f"{entry['steer']:<8}  {entry['overlap']:.3f}  {name}")
        lines.append(f"          {entry['why']}")
        lines.append(f"          terms: {terms}")
    return "\n".join(lines)
