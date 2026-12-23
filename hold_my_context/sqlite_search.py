"""SQLite FTS5 search with BM25 ranking. A persistent index, updated in place.

The database stores note text, so it lives in ``.hold_my_context/`` next to ``index.json`` and is
gitignored. Each notes folder gets its own file, named from the folder's resolved path, so two
folders never share hits. Delete that directory to rebuild. Notes themselves are never written.

Question text is split into words and each word is quoted, so quotes, hyphens, AND, NEAR and other
FTS5 syntax cannot change the query. Words are joined with OR: a natural question does not need
every word to match. Ranking is BM25.

The tokenizer is ``porter unicode61``. Porter maps English forms such as cache/caching together.
It also rewrites some non-English endings, and it does not stem most other languages, so a German
or Hungarian note still matches only the forms that appear in the text. ``unicode61`` folds case
and strips accents, so café matches cafe; that helps typing and can conflate words that differ
only by an accent.

Two-letter tokens are kept, so acronyms such as HR and AI are findable. Tags, summary and synonyms
from the index are separate columns with higher weights than the body: they are short and written
for search. Without an index those columns are empty and only the note text is used.
"""

import hashlib
import re
import sqlite3
from pathlib import Path

from hold_my_context.notes import Note
from hold_my_context.search import Hit

SCHEMA = "1"
TOKEN = re.compile(r"[^\W_]+")
# Function words only. Two-letter acronyms such as HR and AI are not in this list.
STOP = set(
    "a an the and or but not nor so if then than that this these those there here "
    "is are was were be been being am do does did doing done have has had having "
    "can could should would will may might must shall "
    "i me my we our you your he she it its they them their "
    "what when where which who why how "
    "of to in on at by for from with as into about over after before "
    "up out off down just only also very too more most some any all no yes "
    "near".split()
)
# Body is the baseline. Tags and synonyms are short search keys; the summary is one gist sentence.
WEIGHTS = (0.0, 1.0, 3.0, 2.0, 2.5)  # path (unindexed), body, tags, summary, synonyms


def sqlite_search(
    notes: list[Note],
    question: str,
    index: dict | None = None,
    limit: int = 5,
    *,
    folder: Path | None = None,
    home: Path | None = None,
    db: Path | None = None,
) -> list[Hit]:
    """Rank notes with FTS5 BM25. ``folder`` selects the database; ``db`` overrides the path."""
    path = db if db is not None else db_path(folder, home)
    match = match_query(question)
    if not match or limit <= 0:
        sync(path, notes, index, folder)
        return []
    con = open_db(path, folder)
    try:
        sync_db(con, notes, index)
        rows = con.execute(
            "SELECT path, bm25(notes, ?, ?, ?, ?, ?) AS rank FROM notes "
            "WHERE notes MATCH ? ORDER BY rank, path LIMIT ?",
            (*WEIGHTS, match, limit),
        )
        return [Hit(row[0], round(-row[1], 6)) for row in rows]
    finally:
        con.close()


def db_path(folder: Path | None, home: Path | None = None) -> Path:
    if folder is None:
        raise ValueError("sqlite search needs the notes folder or a database path")
    key = hashlib.sha256(str(folder.expanduser().resolve()).encode()).hexdigest()[:16]
    root = (home or Path(".")).expanduser().resolve() / ".hold_my_context"
    return root / f"{key}.sqlite"


def match_query(question: str) -> str:
    terms = []
    seen = set()
    for raw in TOKEN.findall(question):
        term = raw.lower()
        if len(term) < 2 or term in STOP or term in seen:
            continue
        seen.add(term)
        terms.append('"' + term.replace('"', '""') + '"')
    return " OR ".join(terms)


def fields(index: dict | None, path: str) -> tuple[str, str, str]:
    entry = (index or {"notes": {}})["notes"].get(path) or {}
    tags = " ".join(entry.get("tags") or [])
    summary = entry.get("summary") or ""
    synonyms = " ".join(entry.get("synonyms") or [])
    return tags, summary, synonyms


def meta_digest(tags: str, summary: str, synonyms: str) -> str:
    return hashlib.sha256(f"{tags}\n{summary}\n{synonyms}".encode()).hexdigest()[:16]


def open_db(path: Path, folder: Path | None) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return prepare(path, folder)
    except sqlite3.DatabaseError:
        path.unlink(missing_ok=True)
        return prepare(path, folder)


def prepare(path: Path, folder: Path | None) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts5_check USING fts5(x)")
        con.execute("DROP TABLE IF EXISTS fts5_check")
    except sqlite3.OperationalError as error:
        con.close()
        message = str(error).lower()
        if "fts5" in message or "no such module" in message:
            raise ValueError(
                "This Python's SQLite was built without FTS5, which --sqlite search needs."
            ) from error
        raise
    folder_key = str(folder.expanduser().resolve()) if folder is not None else ""
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    stored = dict(con.execute("SELECT key, value FROM meta"))
    if stored.get("schema") != SCHEMA or stored.get("folder", "") != folder_key:
        con.executescript(
            "DROP TABLE IF EXISTS notes; DROP TABLE IF EXISTS files; DELETE FROM meta;"
        )
        con.execute("CREATE TABLE files (path TEXT PRIMARY KEY, digest TEXT NOT NULL, meta TEXT NOT NULL)")
        con.execute(
            "CREATE VIRTUAL TABLE notes USING fts5("
            "path UNINDEXED, body, tags, summary, synonyms, "
            "tokenize = 'porter unicode61 remove_diacritics 1')"
        )
        con.execute("INSERT INTO meta(key, value) VALUES ('schema', ?), ('folder', ?)", (SCHEMA, folder_key))
        con.commit()
    return con


def sync(path: Path, notes: list[Note], index: dict | None, folder: Path | None) -> None:
    con = open_db(path, folder)
    try:
        sync_db(con, notes, index)
    finally:
        con.close()


def sync_db(con: sqlite3.Connection, notes: list[Note], index: dict | None) -> None:
    """Insert new notes, refresh changed text or tags, drop deleted paths. Does not touch the folder."""
    existing = {row[0]: (row[1], row[2]) for row in con.execute("SELECT path, digest, meta FROM files")}
    seen = set()
    for note in notes:
        seen.add(note.path)
        tags, summary, synonyms = fields(index, note.path)
        meta = meta_digest(tags, summary, synonyms)
        previous = existing.get(note.path)
        if previous == (note.digest, meta):
            continue
        if previous:
            con.execute("DELETE FROM notes WHERE path = ?", (note.path,))
            con.execute("DELETE FROM files WHERE path = ?", (note.path,))
        con.execute(
            "INSERT INTO files(path, digest, meta) VALUES (?, ?, ?)",
            (note.path, note.digest, meta),
        )
        con.execute(
            "INSERT INTO notes(path, body, tags, summary, synonyms) VALUES (?, ?, ?, ?, ?)",
            (note.path, note.text, tags, summary, synonyms),
        )
    for path in existing.keys() - seen:
        con.execute("DELETE FROM notes WHERE path = ?", (path,))
        con.execute("DELETE FROM files WHERE path = ?", (path,))
    con.commit()
