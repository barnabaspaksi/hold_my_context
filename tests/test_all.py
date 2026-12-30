"""Offline tests: a small local server plays DeepSeek."""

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
from hold_my_context.notes import Note, read_notes
from hold_my_context.search import search, tfidf


class FakeDeepSeek(BaseHTTPRequestHandler):
    requests: list = []
    drop_once: set = set()
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((dict(self.headers), body))
        notes = json.loads(body["messages"][1]["content"].split("NOTES:\n", 1)[1])
        rows = []
        for note in notes:
            if note["path"] in self.drop_once:
                self.drop_once.discard(note["path"])
                continue
            rows.append({"id": note["id"], "tags": ["Fake Tag", "fake_tag"], "summary": "A summary.",
                         "synonyms": ["zebra"] if note["path"] == "a.md" else []})
        content = json.dumps({"notes": rows})
        reply = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 7}}
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


class EndToEnd(unittest.TestCase):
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
        env = {"DEEPSEEK_API_KEY": "test", "COACH_DEEPSEEK_API_KEY_HEADER": "Authorization",
               "COACH_DEEPSEEK_BASE_URL": f"http://127.0.0.1:{server.server_port}"}
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main(["--index", str(self.index), *args])
        return code, out.getvalue()

    def entries(self):
        return json.loads(self.index.read_text())["notes"]

    def test_tags_all_then_only_changes(self):
        before = {p.name: p.read_text() for p in self.notes.iterdir()}
        self.assertEqual(self.run_cli("tag", str(self.notes))[0], 0)
        self.assertEqual(len(self.entries()), 12)
        self.assertEqual(self.entries()["a.md"]["tags"], ["fake-tag"])
        self.assertEqual(len(FakeDeepSeek.requests), 2)
        headers, second = FakeDeepSeek.requests[1]
        self.assertEqual(headers["Authorization"], "Bearer test")
        self.assertIn("fake-tag", second["messages"][1]["content"])
        self.assertIn("neighbours", second["messages"][1]["content"])
        self.assertEqual({p.name: p.read_text() for p in self.notes.iterdir()}, before)

        self.run_cli("tag", str(self.notes))
        self.assertEqual(len(FakeDeepSeek.requests), 2)  # nothing changed, nothing sent

        (self.notes / "b.md").write_text("changed")
        (self.notes / "c.md").unlink()
        self.run_cli("tag", str(self.notes))
        sent = FakeDeepSeek.requests[2][1]["messages"][1]["content"]
        self.assertIn("b.md", sent)
        self.assertNotIn("a.md", sent)
        self.assertNotIn("c.md", self.entries())

    def test_tags_list_their_notes(self):
        self.run_cli("tag", str(self.notes))
        saved = json.loads(self.index.read_text())["tags"]
        self.assertEqual(saved, {"fake-tag": sorted(self.entries())})
        (self.notes / "c.md").unlink()
        self.run_cli("tag", str(self.notes))
        self.assertNotIn("c.md", json.loads(self.index.read_text())["tags"]["fake-tag"])
        self.assertIn("11  fake-tag", self.run_cli("tags")[1])
        self.assertIn("a.md", self.run_cli("tags", "Fake Tag")[1])

    def test_note_missing_from_reply_is_retried(self):
        FakeDeepSeek.drop_once = {"d.md"}
        self.assertEqual(self.run_cli("tag", str(self.notes))[0], 0)
        self.assertIn("d.md", self.entries())

    def test_http_error_is_reported(self):
        FakeDeepSeek.status = 402
        code, out = self.run_cli("tag", str(self.notes))
        self.assertEqual(code, 1)
        self.assertIn("HTTP 402", out)

    def test_search_uses_synonyms(self):
        self.run_cli("tag", str(self.notes))
        self.assertIn("a.md", self.run_cli("search", "zebra", str(self.notes))[1])


class Units(unittest.TestCase):
    def test_keys_are_masked(self):
        token = "123456789:" + "A" * 35
        self.assertNotIn(token, Note("x.md", f"bot {token} end").safe_text)
        self.assertNotIn("sk-" + "b" * 20, Note("x.md", "sk-" + "b" * 20).safe_text)

    def test_hidden_folders_are_skipped(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / ".trash").mkdir()
            (folder / ".trash" / "old.md").write_text("old")
            (folder / "new.md").write_text("new")
            self.assertEqual([n.path for n in read_notes(folder)], ["new.md"])

    def test_tfidf_ignores_words_every_note_has(self):
        notes = [Note("a.md", "software cache"), Note("b.md", "software software queue")]
        self.assertEqual(tfidf(notes, "software"), [])
        self.assertEqual([h.path for h in tfidf(notes, "software cache")], ["a.md"])
        index = {"notes": {"b.md": {"tags": ["jobs"], "summary": "", "synonyms": []}}}
        self.assertEqual([h.path for h in tfidf(notes, "jobs", index)], ["b.md"])

    def test_no_match_gives_nothing(self):
        self.assertEqual(search([Note("a.md", "cache")], "holiday"), [])


if __name__ == "__main__":
    unittest.main()
