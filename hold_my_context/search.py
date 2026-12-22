"""Keyword search over notes, with or without the tags from the index.

The note text is scored like FolderSource in hold-my-horses (40-line chunks, word counts plus a bonus
per distinct word), so "without tags" is close to what the coach does today. The index fields are
scored the same way and added on top. Nothing is sent to a model.
"""

import re
from dataclasses import dataclass

from hold_my_context.notes import Note

WORD = re.compile(r"[^\W\d_]\w{2,}")
CHUNK_LINES = 40
STOP = set(
    "the and for are but not you your with this that from have has had was were what when where which who "
    "why how does did can could should would will may its our out into about than then them they there "
    "one two some any all only just get got make makes keep same".split()
)


@dataclass(frozen=True)
class Hit:
    path: str
    score: int


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


def score(terms: set[str], found: list[str]) -> int:
    return sum(found.count(t) for t in terms) + 2 * len(terms & set(found))


def search(notes: list[Note], question: str, index: dict | None = None, limit: int = 5) -> list[Hit]:
    terms = set(words(question)) - STOP
    hits = []
    for note in notes:
        lines = note.text.splitlines()
        chunks = ["\n".join(lines[i : i + CHUNK_LINES]) for i in range(0, len(lines), CHUNK_LINES)]
        total = max((score(terms, words(chunk)) for chunk in chunks), default=0)
        entry = (index or {"notes": {}})["notes"].get(note.path)
        if entry:
            extra = " ".join([*entry["tags"], entry["summary"], *entry["synonyms"]])
            total += score(terms, words(extra))
        if total:
            hits.append(Hit(note.path, total))
    hits.sort(key=lambda h: (-h.score, h.path))
    return hits[:limit]
