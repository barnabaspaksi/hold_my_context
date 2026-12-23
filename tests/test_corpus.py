"""Offline tests for word rules, neighbour ranking and the tagging prompt."""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from unittest import mock

from hold_my_context.cli import main
from hold_my_context.corpus import analyse, report
from hold_my_context.notes import Note
from hold_my_context.search import search, words
from tests.test_all import FakeDeepSeek


CACHE = [
    Note("cache.md", "# Caching\nA cache returns a saved answer. The hard part is knowing when it is stale."),
    Note("ttl.md", "# Cache expiry\nA cache entry needs a ttl so a stale answer is not served for long."),
    Note("invalidate.md", "# Cache invalidation\nInvalidate a cache entry when the source data changes."),
]
OTHER = [
    Note(
        "bread.md",
        "# Sourdough\nSourdough bread needs a lively starter, flour, water, salt and a cold ferment.",
    ),
    Note(
        "train.md",
        "# Lisbon train\nThe train to Lisbon leaves at dawn and the tickets are cheaper on Tuesday.",
    ),
    Note("garden.md", "# Tomato seedlings\nTomato seedlings want warm soil, morning sun and even watering."),
]


class WordRules(unittest.TestCase):
    def test_grammar_words_leave_note_counts(self):
        self.assertEqual(words("The cache and the queue"), ["cache", "queue"])
        self.assertEqual(words("Look through the other notes too"), ["look", "notes"])

    def test_two_letter_acronyms_kept_when_capitals_are_deliberate(self):
        self.assertEqual(words("Ask HR about the AI UI"), ["ask", "hr", "ai", "ui"])
        self.assertEqual(words("IT owns the US region"), ["it", "owns", "us", "region"])

    def test_lowercase_grammar_and_hr_in_questions(self):
        self.assertEqual(words("hr policy"), ["hr", "policy"])
        self.assertEqual(words("it is outdated"), ["outdated"])
        self.assertEqual(words("IT policy"), ["it", "policy"])

    def test_shouted_lines_do_not_turn_grammar_into_acronyms(self):
        self.assertEqual(words("IT SUPPORT AND THE US MARKET"), ["support", "market"])
        self.assertEqual(words("# HR POLICY"), ["hr", "policy"])

    def test_hr_question_matches_hr_in_a_note(self):
        found = search(
            [Note("hr.md", "The HR handbook lists leave."), Note("it.md", "Unrelated gardening tips.")],
            "hr policy",
        )
        self.assertEqual([h.path for h in found], ["hr.md"])

    def test_lowercase_it_does_not_search(self):
        notes = [Note("it.md", "The IT team owns laptops.")]
        self.assertEqual(search(notes, "it"), [])
        self.assertEqual([h.path for h in search(notes, "IT")], ["it.md"])

    def test_non_english_keeps_local_grammar_words(self):
        self.assertIn("les", words("Les caches et les files"))


class Neighbours(unittest.TestCase):
    def test_related_notes_rank_ahead_of_unrelated_ones(self):
        profile = analyse(CACHE + OTHER)["by_path"]
        near = [row["path"] for row in profile["cache.md"]["neighbours"]]
        self.assertTrue(near)
        self.assertEqual(near[0] in {"ttl.md", "invalidate.md"}, True)
        self.assertNotIn("bread.md", near[:2])

    def test_long_note_does_not_win_only_by_length(self):
        short = Note("short.md", "# Cache\nA cache stores a saved answer until the ttl expires.")
        related = Note("related.md", "# Stale cache\nA stale cache answer is wrong after the source changes.")
        long = Note(
            "long.md",
            "# Harbour\n" + "The ferry timetable lists the harbour quay and the evening sailing. " * 40,
        )
        near = [row["path"] for row in analyse([short, related, long])["by_path"]["short.md"]["neighbours"]]
        self.assertEqual(near[0], "related.md")

    def test_empty_and_single_note(self):
        self.assertEqual(analyse([])["notes"], 0)
        self.assertEqual(report([]), "0 notes")
        one = analyse([Note("only.md", "# Only\nCache invalidation keeps stored answers honest.")])
        self.assertEqual(one["by_path"]["only.md"]["neighbours"], [])

    def test_titles_come_from_headings_and_secrets_are_masked(self):
        secret = "sk-" + "b" * 20
        note = Note("k.md", f"# Token {secret}\nRotate the api token before Friday.")
        other = Note("o.md", "# Bread\nSourdough starter and flour.")
        entry = analyse([note, other])["by_path"]["k.md"]
        self.assertNotIn(secret, entry["title"])
        self.assertIn("[redacted]", entry["title"])

    def test_report_lists_neighbours(self):
        text = report(CACHE, "cache.md")
        self.assertIn("cache.md", text)
        self.assertIn("Caching", text)
        self.assertIn("ttl.md", text)


class TagPrompt(unittest.TestCase):
    def setUp(self):
        FakeDeepSeek.requests, FakeDeepSeek.drop_once, FakeDeepSeek.status = [], set(), 200
        server = HTTPServer(("127.0.0.1", 0), FakeDeepSeek)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.notes = Path(temp.name) / "notes"
        self.notes.mkdir()
        self.index = Path(temp.name) / "index.json"
        topics = [
            "cache ttl stale answer",
            "queue worker retry job",
            "git branch commit merge",
        ]
        for i, name in enumerate("abcdefghijkl"):
            (self.notes / f"{name}.md").write_text(f"# Note {i}\n{topics[i % 3]} item{i}.\n")
        env = {
            "DEEPSEEK_API_KEY": "test",
            "COACH_DEEPSEEK_API_KEY_HEADER": "Authorization",
            "COACH_DEEPSEEK_BASE_URL": f"http://127.0.0.1:{server.server_port}",
        }
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main(["--index", str(self.index), *args])
        return code, out.getvalue()

    def payload(self, request):
        return json.loads(request[1]["messages"][1]["content"].split("NOTES:\n", 1)[1])

    def test_prompt_carries_neighbours_and_first_run_has_no_tags(self):
        self.assertEqual(self.run_cli("tag", str(self.notes))[0], 0)
        first = self.payload(FakeDeepSeek.requests[0])
        self.assertTrue(all("neighbours" in row and "title" in row for row in first))
        self.assertTrue(all(near["tags"] == [] for row in first for near in row["neighbours"]))
        later = self.payload(FakeDeepSeek.requests[1])
        self.assertTrue(any(near["tags"] for row in later for near in row["neighbours"]))
        system = FakeDeepSeek.requests[0][1]["messages"][0]["content"]
        self.assertIn("NEIGHBOURS", system)
        self.assertIn("separate this note", system)

    def test_neighbour_titles_and_tags_are_masked(self):
        secret = "sk-" + "c" * 20
        (self.notes / "a.md").write_text(f"# Secret {secret}\nCache answers.\n")
        self.run_cli("tag", str(self.notes))
        # Force a second tag of b.md so a.md can appear as a neighbour with a stored tag.
        saved = json.loads(self.index.read_text())
        saved["notes"]["a.md"]["tags"] = [secret]
        self.index.write_text(json.dumps(saved))
        (self.notes / "b.md").write_text("# Cache\nChanged cache note.\n")
        self.run_cli("tag", str(self.notes))
        sent = FakeDeepSeek.requests[-1][1]["messages"][1]["content"]
        self.assertNotIn(secret, sent)

    def test_editing_one_note_does_not_resend_the_others(self):
        self.run_cli("tag", str(self.notes))
        sent_before = len(FakeDeepSeek.requests)
        (self.notes / "b.md").write_text("# Changed\nQueue workers and retries.\n")
        self.run_cli("tag", str(self.notes))
        self.assertEqual(len(FakeDeepSeek.requests), sent_before + 1)
        sent = FakeDeepSeek.requests[-1][1]["messages"][1]["content"]
        self.assertIn("b.md", sent)
        self.assertNotIn('"path": "a.md"', sent)

    def test_stats_command_needs_no_key(self):
        code, out = self.run_cli("stats", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("notes", out)
        self.assertIn("closest", out)


class StatsCli(unittest.TestCase):
    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "notes"
            folder.mkdir()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["stats", str(folder)])
            self.assertEqual(code, 0)
            self.assertIn("0 notes", out.getvalue())
