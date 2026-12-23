"""Closest notes in the collection, used to inform tagging. No model call.

Neighbours are ranked by tf-idf cosine. Cosine divides by vector length, so a long note
does not win just because it has more words. Rare words count more than words found
across the folder. The model sees the neighbours and judges whether they are related;
this module only ranks them.
"""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from hold_my_context.notes import KEYS, Note
from hold_my_context.search import words

NEIGHBOURS = 5  # closest notes shown with each note; enough to see the local topic, cheap in tokens
TITLE_CHARS = 80  # keep neighbour titles short in the prompt
HEADING = re.compile(r"^#+[ \t]+(.+)$")


def title_of(note: Note) -> str:
    """First markdown heading, or the file name. Masked like the note text."""
    for line in note.safe_text.splitlines():
        match = HEADING.match(line.strip())
        if match and match.group(1).strip():
            return mask(match.group(1).strip())[:TITLE_CHARS]
    return mask(Path(note.path).stem)[:TITLE_CHARS]


def mask(text: str) -> str:
    return KEYS.sub("[redacted]", text)


def analyse(notes: list[Note]) -> dict:
    """Per-note title and closest neighbours, from masked note text."""
    ranked = closest(notes)
    by_path = {}
    for note, near in zip(notes, ranked):
        by_path[note.path] = {"title": title_of(note), "neighbours": near}
    return {"notes": len(notes), "by_path": by_path}


def closest(notes: list[Note]) -> list[list[dict]]:
    """For each note, the nearest others by tf-idf cosine, highest first."""
    vectors = tfidf_vectors(notes)
    index: dict[str, list[int]] = defaultdict(list)
    for i, vec in enumerate(vectors):
        for word in vec:
            index[word].append(i)
    k = min(NEIGHBOURS, max(len(notes) - 1, 0))
    found = []
    for i, vec in enumerate(vectors):
        scores: dict[int, float] = defaultdict(float)
        for word, weight in vec.items():
            for j in index[word]:
                if j != i:
                    scores[j] += weight * vectors[j][word]
        top = sorted(scores.items(), key=lambda item: (-item[1], notes[item[0]].path))[:k]
        found.append(
            [
                {"path": notes[j].path, "title": title_of(notes[j]), "score": round(score, 3)}
                for j, score in top
                if score > 0
            ]
        )
    return found


def tfidf_vectors(notes: list[Note]) -> list[dict[str, float]]:
    bags = [Counter(words(note.safe_text)) for note in notes]
    spread = Counter(word for bag in bags for word in bag)
    n = len(notes)
    vectors = []
    for bag in bags:
        weights = {}
        for word, tf in bag.items():
            idf = math.log(n / spread[word]) if n and spread[word] else 0.0
            if idf > 0:
                weights[word] = (1 + math.log(tf)) * idf
        norm = math.sqrt(sum(value * value for value in weights.values()))
        vectors.append({word: value / norm for word, value in weights.items()} if norm else {})
    return vectors


def report(notes: list[Note], path: str | None = None) -> str:
    """Human-readable neighbour lists for the stats command."""
    profile = analyse(notes)
    if not notes:
        return "0 notes"
    lines = [
        f"{profile['notes']} notes",
        "closest notes by tf-idf cosine; the model judges whether they are related",
        "",
    ]
    rows = profile["by_path"]
    if path:
        if path not in rows:
            raise ValueError(f"no note named {path}")
        rows = {path: rows[path]}
    for name, entry in rows.items():
        lines.append(f"{name}  {entry['title']}")
        if not entry["neighbours"]:
            lines.append("          (no close notes)")
        for near in entry["neighbours"]:
            lines.append(f"          {near['score']:.3f}  {near['path']}  {near['title']}")
    return "\n".join(lines)
