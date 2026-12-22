"""Keyword search over notes, with or without the tags from the index.

The note text is scored like FolderSource in hold-my-horses (40-line chunks, word counts plus a bonus
per distinct word), so "without tags" is close to what the coach does today. The index fields are
scored the same way and added on top. Nothing is sent to a model.
"""

import math
import re
from collections import Counter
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
    score: float


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


def score(terms: set[str], found: list[str]) -> int:
    return sum(found.count(t) for t in terms) + 2 * len(terms & set(found))


def index_text(index: dict | None, path: str) -> str:
    entry = (index or {"notes": {}})["notes"].get(path)
    return " ".join([*entry["tags"], entry["summary"], *entry["synonyms"]]) if entry else ""


def tfidf(notes: list[Note], question: str, index: dict | None = None, limit: int = 100) -> list[Hit]:
    """Pre-screen without a model: rare words count more, words found in every note count nothing.

    So a tag that is too broad (every note is "software") does no harm, it just stops mattering.
    """
    terms = set(words(question)) - STOP
    counts = {n.path: Counter(words(n.text + "\n" + index_text(index, n.path))) for n in notes}
    spread = Counter(word for count in counts.values() for word in count)
    hits = []
    for path, count in counts.items():
        weights = {w: (1 + math.log(n)) * math.log(len(notes) / spread[w]) for w, n in count.items()}
        total = sum(weights.get(t, 0) * math.log(len(notes) / spread[t]) for t in terms if t in count)
        if total:
            hits.append(Hit(path, round(total / math.hypot(*weights.values()), 3)))
    hits.sort(key=lambda h: (-h.score, h.path))
    return hits[:limit]


def search(notes: list[Note], question: str, index: dict | None = None, limit: int = 5) -> list[Hit]:
    terms = set(words(question)) - STOP
    hits = []
    for note in notes:
        lines = note.text.splitlines()
        chunks = ["\n".join(lines[i : i + CHUNK_LINES]) for i in range(0, len(lines), CHUNK_LINES)]
        total = max((score(terms, words(chunk)) for chunk in chunks), default=0)
        total += score(terms, words(index_text(index, note.path)))
        if total:
            hits.append(Hit(note.path, total))
    hits.sort(key=lambda h: (-h.score, h.path))
    return hits[:limit]
