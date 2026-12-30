"""Offline tests for note-map search. A small local server plays DeepSeek."""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from hold_my_context.cli import main
from hold_my_context.map_search import (
    SYSTEM,
    approx_tokens,
    build_map,
    fuse,
    map_line,
    parse_picks,
    title_of,
    user_prompt,
)
from hold_my_context.notes import Note, read_notes
from hold_my_context.search import Hit
from hold_my_context.sqlite_search import sqlite_search


class FakeDeepSeek(BaseHTTPRequestHandler):
    requests: list = []
    picks: list = []
    status = 200
    raw_content: str | None = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        if self.raw_content is not None:
            content = self.raw_content
        else:
            content = json.dumps({"notes": list(self.picks)})
        reply = {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        }
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


def write_notes(folder: Path, files: dict[str, str]) -> list[Note]:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return read_notes(folder)


class MapBuild(unittest.TestCase):
    def test_one_short_line_per_note_with_title_and_tags(self):
        notes = [
            Note("tools/Docker.md", "# Docker\n\nPackages a process.\n"),
            Note("plain.md", "no heading here\n"),
        ]
        index = {
            "notes": {
                "tools/Docker.md": {"tags": ["containers", "images"], "summary": "", "synonyms": []}
            }
        }
        text = build_map(notes, index)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "tools/Docker.md | Docker | containers, images")
        self.assertEqual(lines[1], "plain.md | plain")
        self.assertTrue(all(len(line) < 120 for line in lines))

    def test_untagged_map_and_repeated_or_missing_titles(self):
        notes = [
            Note("a/Notes.md", "# Notes\n"),
            Note("b/Notes.md", "# Notes\n"),
            Note("c/file-name.md", "just text\n"),
        ]
        lines = build_map(notes).splitlines()
        self.assertEqual(lines[0], "a/Notes.md | Notes")
        self.assertEqual(lines[1], "b/Notes.md | Notes")
        self.assertEqual(lines[2], "c/file-name.md | c/file-name")
        self.assertEqual(len(set(lines)), 3)

    def test_title_comes_from_first_heading(self):
        self.assertEqual(title_of(Note("x.md", "intro\n# Real title\n# Later\n")), "Real title")

    def test_approx_tokens_is_characters_over_four(self):
        self.assertEqual(approx_tokens(""), 0)
        self.assertEqual(approx_tokens("abcd"), 1)
        self.assertEqual(approx_tokens("abcde"), 2)


class CombineAndParse(unittest.TestCase):
    def test_parse_drops_unknown_duplicate_and_malformed_picks(self):
        known = {"a.md", "b.md"}
        answer = {"notes": ["a.md", "missing.md", "a.md", 3, {"path": "b.md"}, "b.md"]}
        self.assertEqual(parse_picks(answer, known), ["a.md", "b.md"])
        self.assertEqual(parse_picks({"notes": "a.md"}, known), [])
        self.assertEqual(parse_picks(["a.md"], known), [])
        self.assertEqual(parse_picks({"notes": []}, known), [])

    def test_fusion_keeps_model_picks_and_sqlite_hits(self):
        hits = fuse(["meaning.md"], [Hit("words.md", 1.2), Hit("meaning.md", 0.4)], 5)
        paths = [h.path for h in hits]
        self.assertEqual(set(paths), {"meaning.md", "words.md"})
        self.assertEqual(paths[0], "meaning.md")  # appears in both lists


class PromptAndSearch(unittest.TestCase):
    def setUp(self):
        FakeDeepSeek.requests, FakeDeepSeek.picks = [], []
        FakeDeepSeek.status, FakeDeepSeek.raw_content = 200, None
        server = HTTPServer(("127.0.0.1", 0), FakeDeepSeek)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.notes = self.root / "notes"
        self.notes.mkdir()
        self.index = self.root / "index.json"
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
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--index", str(self.index), *args])
        return code, out.getvalue(), err.getvalue()

    def test_prompt_puts_stable_text_first_and_question_last(self):
        write_notes(self.notes, {"a.md": "# Alpha\n\ncache values\n", "b.md": "# Beta\n\nother\n"})
        FakeDeepSeek.picks = ["a.md"]
        code, _, _ = self.run_cli("search", "--map", "first question", str(self.notes))
        self.assertEqual(code, 0)
        first = FakeDeepSeek.requests[0]
        self.assertEqual(first["messages"][0], {"role": "system", "content": SYSTEM})
        user = first["messages"][1]["content"]
        self.assertTrue(user.startswith("MAP:\n"))
        self.assertLess(user.index("MAP:\n"), user.index("QUESTION:"))
        self.assertTrue(user.endswith("QUESTION:\nfirst question"))
        self.assertNotIn("first question", first["messages"][0]["content"])
        self.assertEqual(user_prompt("x", "q"), "MAP:\nx\n\nQUESTION:\nq")

        FakeDeepSeek.picks = ["b.md"]
        self.run_cli("search", "--map", "second question", str(self.notes))
        second = FakeDeepSeek.requests[1]["messages"][1]["content"]
        prefix = user[: user.rindex("QUESTION:")]
        self.assertTrue(second.startswith(prefix))
        self.assertTrue(second.endswith("QUESTION:\nsecond question"))

    def test_combines_model_pick_with_sqlite_word_match(self):
        write_notes(
            self.notes,
            {
                "backups.md": "# Backups\n\nRestore from copies after a failure.\n",
                "cache.md": "# Cache\n\nThe cache stores values for later.\n",
            },
        )
        FakeDeepSeek.picks = ["backups.md"]
        sqlite = sqlite_search(
            read_notes(self.notes), "cache", None, 5, folder=self.notes, home=self.root
        )
        self.assertEqual([h.path for h in sqlite], ["cache.md"])
        code, out, err = self.run_cli("search", "--map", "cache", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("backups.md", out)
        self.assertIn("cache.md", out)
        self.assertIn("tokens: 11 in, 3 out", err)

    def test_empty_model_picks_still_return_sqlite_hits(self):
        write_notes(self.notes, {"cache.md": "# Cache\n\nThe cache stores values.\n"})
        FakeDeepSeek.picks = []
        code, out, _ = self.run_cli("search", "--map", "cache", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("cache.md", out)

    def test_bad_reply_keeps_only_real_notes(self):
        write_notes(
            self.notes,
            {"keep.md": "# Keep\n\ncache here\n", "other.md": "# Other\n\nunrelated\n"},
        )
        FakeDeepSeek.raw_content = json.dumps(
            {"notes": ["missing.md", "keep.md", "keep.md", 9, "other.md"]}
        )
        code, out, _ = self.run_cli("search", "--map", "--limit", "5", "holiday", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("keep.md", out)
        self.assertIn("other.md", out)
        self.assertNotIn("missing.md", out)

    def test_malformed_json_object_falls_back_to_sqlite(self):
        write_notes(self.notes, {"cache.md": "# Cache\n\nThe cache stores values.\n"})
        FakeDeepSeek.raw_content = "not-json"
        code, out, err = self.run_cli("search", "--map", "cache", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("cache.md", out)
        self.assertIn("Using SQLite results only.", err)

    def test_http_failure_falls_back_to_sqlite(self):
        write_notes(self.notes, {"cache.md": "# Cache\n\nThe cache stores values.\n"})
        FakeDeepSeek.status = 500
        code, out, err = self.run_cli("search", "--map", "cache", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("cache.md", out)
        self.assertIn("HTTP 500", err)
        self.assertIn("Using SQLite results only.", err)

    def test_missing_key_falls_back_to_sqlite(self):
        write_notes(self.notes, {"cache.md": "# Cache\n\nThe cache stores values.\n"})
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            code, out, err = self.run_cli("search", "--map", "cache", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("cache.md", out)
        self.assertIn("No API key", err)
        self.assertIn("Using SQLite results only.", err)
        self.assertEqual(FakeDeepSeek.requests, [])

    def test_keys_in_title_tags_and_question_are_masked(self):
        token = "sk-" + "b" * 20
        write_notes(self.notes, {"secret.md": f"# Title {token}\n\nplain body\n"})
        self.index.write_text(
            json.dumps(
                {
                    "notes": {
                        "secret.md": {
                            "tags": [token, "ok"],
                            "summary": "s",
                            "synonyms": [],
                            "stamp": "x",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        FakeDeepSeek.picks = ["secret.md"]
        code, _, _ = self.run_cli("search", "--map", f"find {token}", str(self.notes))
        self.assertEqual(code, 0)
        sent = json.dumps(FakeDeepSeek.requests[0])
        self.assertNotIn(token, sent)
        self.assertIn("[redacted]", sent)
        local = map_line(Note("secret.md", f"# Title {token}\n"), {"notes": {"secret.md": {"tags": [token]}}})
        self.assertNotIn(token, local)

    def test_size_limit_falls_back_without_calling_the_model(self):
        files = {f"n{i}.md": f"# Note {i}\n\ncache\n" for i in range(3)}
        write_notes(self.notes, files)
        with mock.patch("hold_my_context.map_search.MAX_NOTES", 2):
            code, out, err = self.run_cli("search", "--map", "cache", str(self.notes))
            map_code, map_out, _ = self.run_cli("map", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("limited to 2 notes", err)
        self.assertIn("Using SQLite results only.", err)
        self.assertIn("n0.md", out)
        self.assertEqual(FakeDeepSeek.requests, [])
        self.assertEqual(map_code, 0)
        self.assertIn("n0.md", map_out)
        self.assertIn("n1.md", map_out)
        self.assertIn("n2.md", map_out)
        self.assertIn("still lists every note", map_out)

    def test_map_command_prints_size_without_a_model_call(self):
        write_notes(self.notes, {"a.md": "# Alpha\n", "b.md": "# Beta\n"})
        code, out, _ = self.run_cli("map", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("2 notes,", out)
        self.assertIn("characters", out)
        self.assertIn("about", out)
        self.assertIn("tokens", out)
        self.assertIn("a.md | Alpha", out)
        self.assertEqual(FakeDeepSeek.requests, [])

    def test_other_approaches_make_no_model_call(self):
        write_notes(self.notes, {"a.md": "# Alpha\n\ncache values\n", "b.md": "# Beta\n\nother\n"})
        questions = self.root / "questions.json"
        questions.write_text(json.dumps([{"question": "cache", "expect": ["a.md"]}]), encoding="utf-8")
        for args in (
            ("search", "cache", str(self.notes)),
            ("search", "--tfidf", "cache", str(self.notes)),
            ("search", "--sqlite", "cache", str(self.notes)),
            ("eval", "--questions", str(questions), str(self.notes)),
            ("map", str(self.notes)),
        ):
            code, _, _ = self.run_cli(*args)
            self.assertEqual(code, 0, args)
        self.assertEqual(FakeDeepSeek.requests, [])

    def test_eval_map_is_opt_in_and_reports_tokens(self):
        write_notes(self.notes, {"a.md": "# Alpha\n\ncache values\n"})
        questions = self.root / "questions.json"
        questions.write_text(json.dumps([{"question": "cache", "expect": ["a.md"]}]), encoding="utf-8")
        FakeDeepSeek.picks = ["a.md"]
        code, out, _ = self.run_cli("eval", "--map", "--questions", str(questions), str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("map", out)
        self.assertIn("map tokens: 11 in, 3 out", out)
        self.assertEqual(len(FakeDeepSeek.requests), 1)

    def test_tags_appear_on_the_map_when_present(self):
        write_notes(self.notes, {"a.md": "# Alpha\n\nbody\n"})
        self.index.write_text(
            json.dumps({"notes": {"a.md": {"tags": ["storage"], "summary": "s", "synonyms": []}}}),
            encoding="utf-8",
        )
        FakeDeepSeek.picks = []
        self.run_cli("search", "--map", "anything", str(self.notes))
        user = FakeDeepSeek.requests[0]["messages"][1]["content"]
        self.assertIn("a.md | Alpha | storage", user)


if __name__ == "__main__":
    unittest.main()
