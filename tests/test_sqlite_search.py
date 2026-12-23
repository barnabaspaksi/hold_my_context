"""Offline tests for SQLite FTS5 search."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from hold_my_context.cli import main
from hold_my_context.notes import Note, read_notes
from hold_my_context.sqlite_search import match_query, sqlite_search


def write_notes(folder: Path, files: dict[str, str]) -> list[Note]:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return read_notes(folder)


class SqliteSearch(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "notes"
        self.folder.mkdir()
        self.db = self.root / "notes.sqlite"

    def search(self, notes, question, index=None, limit=10):
        return sqlite_search(notes, question, index, limit, folder=self.folder, db=self.db)

    def test_ranks_stronger_match_first(self):
        files = {f"other{i}.md": "A queue of background jobs and workers." for i in range(12)}
        files["once.md"] = "The cache holds one value for later."
        files["often.md"] = "cache cache cache cache. The cache is the cache."
        notes = write_notes(self.folder, files)
        hits = self.search(notes, "cache")
        self.assertEqual([h.path for h in hits], ["often.md", "once.md"])
        self.assertGreater(hits[0].score, hits[1].score)

    def test_question_punctuation_and_operators_are_literal(self):
        notes = write_notes(
            self.folder,
            {
                "cache.md": "Cache invalidation is hard.",
                "and.md": "Cats and dogs share a house.",
            },
        )
        for question in (
            'why is my "cache" outdated?',
            "cache-invalidation",
            "cache AND invalidation",
            "NEAR cache",
            "cache OR queue",
            "cache:invalidation",
            "(cache)",
        ):
            hits = self.search(notes, question)
            self.assertTrue(hits, question)
            self.assertEqual(hits[0].path, "cache.md", question)
        self.assertEqual(match_query('foo "bar" AND NEAR'), '"foo" OR "bar"')

    def test_not_every_word_must_match(self):
        notes = write_notes(self.folder, {"cache.md": "A cache stores answers.", "other.md": "Unrelated."})
        hits = self.search(notes, "holiday cache zebra")
        self.assertEqual([h.path for h in hits], ["cache.md"])

    def test_word_forms_and_short_acronyms(self):
        notes = write_notes(
            self.folder,
            {
                "cache.md": "Caching avoids repeat work.",
                "hr.md": "HR handles hiring. AI tools help.",
                "cafe.md": "We met at a café.",
            },
        )
        self.assertEqual([h.path for h in self.search(notes, "cache")], ["cache.md"])
        self.assertEqual([h.path for h in self.search(notes, "HR")], ["hr.md"])
        self.assertEqual([h.path for h in self.search(notes, "AI")], ["hr.md"])
        self.assertEqual([h.path for h in self.search(notes, "cafe")], ["cafe.md"])

    def test_uses_tags_summary_and_synonyms_when_present(self):
        notes = write_notes(self.folder, {"plain.md": "Nothing about the query words here."})
        self.assertEqual(self.search(notes, "zebra"), [])
        index = {
            "notes": {
                "plain.md": {
                    "tags": ["wildlife"],
                    "summary": "A striped animal.",
                    "synonyms": ["zebra"],
                }
            }
        }
        self.assertEqual([h.path for h in self.search(notes, "zebra", index)], ["plain.md"])
        self.assertEqual([h.path for h in self.search(notes, "wildlife", index)], ["plain.md"])

    def test_incremental_text_change_and_delete(self):
        notes = write_notes(
            self.folder,
            {"keep.md": "alpha token", "change.md": "bravo token", "gone.md": "charlie token"},
        )
        self.assertEqual([h.path for h in self.search(notes, "bravo")], ["change.md"])
        (self.folder / "change.md").write_text("delta token", encoding="utf-8")
        (self.folder / "gone.md").unlink()
        (self.folder / "new.md").write_text("echo token", encoding="utf-8")
        notes = read_notes(self.folder)
        self.assertEqual(self.search(notes, "bravo"), [])
        self.assertEqual([h.path for h in self.search(notes, "delta")], ["change.md"])
        self.assertEqual(self.search(notes, "charlie"), [])
        self.assertEqual([h.path for h in self.search(notes, "echo")], ["new.md"])
        self.assertEqual([h.path for h in self.search(notes, "alpha")], ["keep.md"])

    def test_tag_change_without_note_change(self):
        notes = write_notes(self.folder, {"a.md": "plain body text"})
        index = {"notes": {"a.md": {"tags": ["old"], "summary": "Old.", "synonyms": ["former"]}}}
        self.assertEqual([h.path for h in self.search(notes, "former", index)], ["a.md"])
        index = {"notes": {"a.md": {"tags": ["new"], "summary": "New.", "synonyms": ["later"]}}}
        self.assertEqual(self.search(notes, "former", index), [])
        self.assertEqual([h.path for h in self.search(notes, "later", index)], ["a.md"])
        self.assertEqual((self.folder / "a.md").read_text(encoding="utf-8"), "plain body text")

    def test_folders_do_not_mix(self):
        other = self.root / "other"
        other.mkdir()
        notes_a = write_notes(self.folder, {"same.md": "alphatokenxyz only here"})
        notes_b = write_notes(other, {"same.md": "bravotokenxyz only here"})
        db_a = self.root / "a.sqlite"
        db_b = self.root / "b.sqlite"
        self.assertEqual(sqlite_search(notes_a, "bravotokenxyz", db=db_a, folder=self.folder), [])
        self.assertEqual(sqlite_search(notes_b, "alphatokenxyz", db=db_b, folder=other), [])
        self.assertEqual(
            [h.path for h in sqlite_search(notes_a, "alphatokenxyz", db=db_a, folder=self.folder)],
            ["same.md"],
        )
        self.assertEqual(
            [h.path for h in sqlite_search(notes_b, "bravotokenxyz", db=db_b, folder=other)],
            ["same.md"],
        )

    def test_rebuild_after_delete_and_notes_untouched(self):
        notes = write_notes(self.folder, {"a.md": "cache value"})
        before = {p: (p.read_text(encoding="utf-8"), p.stat().st_mtime_ns) for p in self.folder.rglob("*.md")}
        self.assertEqual([h.path for h in self.search(notes, "cache")], ["a.md"])
        self.db.unlink()
        self.assertEqual([h.path for h in self.search(notes, "cache")], ["a.md"])
        after = {p: (p.read_text(encoding="utf-8"), p.stat().st_mtime_ns) for p in self.folder.rglob("*.md")}
        self.assertEqual(before, after)

    def test_cli_sqlite_flag(self):
        write_notes(self.folder, {"a.md": "The cache stores values.", "b.md": "Queues and jobs."})
        index = self.root / "index.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = main(["--index", str(index), "search", "--sqlite", "cache", str(self.folder)])
        self.assertEqual(code, 0)
        self.assertIn("a.md", buf.getvalue())
        self.assertNotIn("b.md", buf.getvalue())
        self.assertTrue(any((self.root / ".hold_my_context").glob("*.sqlite")))


if __name__ == "__main__":
    unittest.main()
