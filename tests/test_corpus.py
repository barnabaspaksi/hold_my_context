"""Offline tests for word rules, corpus statistics and tagging steer."""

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


SOFTWARE = [
    "Software systems use cache and stale data so that code on the server stays reliable. "
    "The ttl and invalidate matter when the service handles requests.",
    "Software systems use index and lookup so that code on the server stays reliable. "
    "The btree and scan matter when the service handles requests.",
    "Software systems use queue and worker so that code on the server stays reliable. "
    "The retry and job matter when the service handles requests.",
    "Software systems use thread and lock so that code on the server stays reliable. "
    "The race and mutex matter when the service handles requests.",
    "Software systems use token and login so that code on the server stays reliable. "
    "The session and identity matter when the service handles requests.",
    "Software systems use docker and image so that code on the server stays reliable. "
    "The container and layer matter when the service handles requests.",
]

SCATTERED = [
    "Sourdough bread needs a lively starter, flour, water, salt, and a long cold ferment.",
    "The train to Lisbon leaves at dawn and the tickets are cheaper on Tuesday.",
    "Tomato seedlings want warm soil, morning sun, and even watering after transplant.",
    "A minor seventh chord uses the root, minor third, fifth, and minor seventh.",
    "The hiking trail climbs through pine forest to a lake with granite shores.",
    "Invoice the client after delivery and record the payment in the ledger.",
]

# Longer notes that share field words without an identical template sentence.
FIELD = [
    "The server handles each request and writes a log line when the call finishes. "
    "Keep the public API small so clients do not depend on internal data structures. "
    "A timeout stops the call when a dependency is too slow to answer.",
    "Store configuration outside the code so the same build can run in two environments. "
    "Review the change in a pull request before it lands on the main branch. "
    "Measure latency at the edge, not only inside one function.",
    "Validate input at the boundary and reject a request that cannot be trusted. "
    "A failing test should name the behaviour that broke, not the line number. "
    "Cache the expensive read, and expire the entry when the source data changes.",
    "Use a queue when the work can finish after the response has already been sent. "
    "An index helps a lookup, but every write must update that index too. "
    "Limit retries so a brief outage does not turn into a flood of extra requests.",
    "The process keeps request state in memory until the response is written. "
    "Split a large module when unrelated changes keep touching the same file. "
    "Record an error with enough context to debug it after the request is gone.",
    "Prefer a simple schema until the query pattern is actually known. "
    "Authenticate the caller before any handler reads private data. "
    "Ship a small change, watch the metrics, then continue.",
]


def notes_from(texts: list[str], prefix: str = "n") -> list[Note]:
    return [Note(f"{prefix}{i}.md", text) for i, text in enumerate(texts)]


def field_notes() -> list[Note]:
    notes = []
    for i in range(24):
        text = f"{FIELD[i % 6]} {FIELD[(i + 1) % 6]} Extra detail item{i}."
        notes.append(Note(f"f{i}.md", text))
    return notes


SOFT_SUB = [
    "Cache the saved answer and expire it when the source becomes stale.",
    "An index speeds lookups on a large table at the cost of extra writes.",
    "Put background jobs on a queue so the caller can finish quickly.",
    "A lock protects shared memory when two threads write the same data.",
    "Check the login token on each request before reading private rows.",
    "Package the app in a container so the same image runs on any host.",
    "A unit test should fail when the function behaviour breaks.",
    "A trace shows one request as it crosses several services.",
    "Keep unfinished work on a branch until review is done.",
    "Objects live on the heap after the function that created them returns.",
    "A timeout stops waiting when another service is stuck.",
    "Apply each schema migration once and record that it ran.",
    "Version a breaking API change and document the error.",
    "Structured logs are easier to search than a prose line.",
    "Read configuration at startup and fail if a key is missing.",
    "Split a module when unrelated changes keep touching the same file.",
    "Return a cursor so long results can be read page by page.",
    "Rate limiting stops one client from flooding the service.",
    "A backup is useful only after restore has been tried.",
    "Give each process only the rights it needs.",
    "A feature flag lets a change ship dark and turn on later.",
    "Profile the hot path before rewriting slow code.",
    "An idempotent handler can run twice without a double effect.",
    "A readiness check tells the balancer when to send traffic.",
    "Size the connection pool for the database, not the thread count.",
    "Blue green deploy keeps the old version ready to take traffic.",
    "A circuit breaker stops calling a dependency that keeps failing.",
    "Hash static file names so caches can keep them for a long time.",
    "Bound the queue so a slow consumer cannot exhaust memory.",
    "Review small diffs and ask what happens on failure.",
    "A major version tells clients that the change is incompatible.",
    "Alert on user pain and keep the runbook next to the alert.",
]
FIELD_LINES = [
    "The server handles the request and records an error if the client sends bad data.",
    "Keep the change small so the service stays easy to test.",
    "A slow dependency should not block the whole request.",
    "Write enough context to debug the failure later.",
]
SCATTER_NOTES = [
    "Amber violin resin bow horsehair concert hall. Rosin the bow before the recital.",
    "Basalt cliff tidepool anemone gull lighthouse. Count the nests at dusk.",
    "Cedar canoe paddle river portage birch. Repair the hull with pitch.",
    "Damask curtain loom shuttle indigo dye vat. Wind the warp tightly.",
    "Ember forge anvil tongs bellows horseshoe. Quench the iron in brine.",
    "Fennel pollen hive smoker honeycomb beeswax. Wear the veil near the frames.",
    "Garnet necklace clasp jeweller loupe. Polish the setting with rouge.",
    "Hazel dormouse hedgerow acorn hibernate burrow. Leave the nest undisturbed.",
    "Ivory piano key felt hammer damper pedalboard. Regulate the action yearly.",
    "Jasper canyon hoodoo sandstone rim overlook. Stay behind the rail.",
    "Kelp otter urchin reef diver snorkel. Watch the surge near the rocks.",
    "Lichen tundra caribou bog cranberry. Walk on the marked boards.",
    "Marble quarry chisel dust slab polish. Wet the blade while cutting.",
    "Nectar hummingbird fuchsia feeder syrup. Rinse the feeder twice a week.",
    "Obsidian arrowhead flake knapping flint core. Wear eye protection.",
    "Pumice soapstone carving rasp sandpaper grit. Work from coarse to fine.",
    "Quartz wristwatch gear escapement mainspring jewel. Demagnetise the movement.",
    "Rhubarb crumble custard oat topping dessert. Cool the dish before serving.",
    "Saffron risotto broth parmesan rind. Toast the grains in butter.",
    "Thimble quilt batting calico patch binding. Press each seam flat.",
    "Ukulele fret nylon strum island song. Tune to reentrant pitch.",
    "Terrarium pebble mist spray tropical fern. Drain excess moisture.",
    "Walnut chessboard maple square. Oil the wood lightly.",
    "Xylophone mallet rosewood bar resonator tube. Store the bars flat.",
    "Yacht keel rudder winch mainsail. Reef early when the wind rises.",
    "Zephyr kite string tail spool meadow breeze. Launch into a steady wind.",
    "Apricot jam pectin jar paraffin seal. Skim the foam while boiling.",
    "Bamboo flute membrane blowhole fingerhole melody. Oil the bore monthly.",
    "Cobalt pigment glaze porcelain shelf cone. Fire slowly through the soak.",
    "Monsoon umbrella gutter puddle raincoat. Clear the downpipe in autumn.",
    "Egret marsh reed heron rookery mudflat. Keep to the hide path.",
    "Fjord foghorn quay bollard customs. Tie off before the swell arrives.",
]


def clip_note(text: str, length: str) -> str:
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    if length == "short":
        return sentences[0] + "."
    if length == "medium":
        return ". ".join(sentences) + "."
    extra = sentences + [sentences[-1] + " once more"]
    return ". ".join(extra) + "."


def controlled(structure: str, length: str) -> list[Note]:
    notes = []
    n = 32
    for i in range(n):
        if structure == "connected":
            kind = "soft"
        elif structure == "scattered":
            kind = "scatter"
        else:
            kind = "soft" if i < 24 else "scatter"
        size = length if length != "mixedlen" else ("short", "medium", "long")[i % 3]
        if kind == "soft":
            if size == "short":
                text = SOFT_SUB[i].split(".")[0] + ". The server records the request."
            elif size == "medium":
                text = SOFT_SUB[i] + " " + FIELD_LINES[i % 4]
            else:
                text = SOFT_SUB[i] + " " + " ".join(FIELD_LINES)
        else:
            text = clip_note(SCATTER_NOTES[i], size)
        notes.append(Note(f"{kind}{i}.md", text))
    return notes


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


class Statistics(unittest.TestCase):
    def test_connected_notes_steer_specific_scattered_steer_general(self):
        connected = analyse(notes_from(SOFTWARE, "s"))
        field = analyse(field_notes())
        scattered = analyse(notes_from(SCATTERED, "c"))
        self.assertTrue(all(e["steer"] == "specific" for e in connected["by_path"].values()))
        self.assertTrue(all(e["steer"] == "specific" for e in field["by_path"].values()))
        self.assertTrue(all(e["steer"] == "general" for e in scattered["by_path"].values()))

    def test_mixed_folder_is_judged_per_note(self):
        mixed = notes_from(SOFTWARE, "s") + notes_from(SCATTERED, "c")
        profile = analyse(mixed)["by_path"]
        self.assertEqual(profile["s0.md"]["steer"], "specific")
        self.assertEqual(profile["c0.md"]["steer"], "general")
        field_mixed = analyse(field_notes() + notes_from(SCATTERED, "c"))["by_path"]
        self.assertEqual(field_mixed["f0.md"]["steer"], "specific")
        self.assertEqual(field_mixed["c0.md"]["steer"], "general")

    def test_distinctive_terms_prefer_rare_words(self):
        profile = analyse(notes_from(SOFTWARE, "s"))
        terms = profile["by_path"]["s0.md"]["terms"]
        self.assertTrue({"cache", "stale", "ttl", "invalidate"} & set(terms))
        self.assertNotIn("software", terms)

    def test_shared_words_see_a_topic_that_tfidf_drops(self):
        profile = analyse(notes_from(SOFTWARE, "s"))
        self.assertGreaterEqual(profile["by_path"]["s0.md"]["shared"], 3.0)

    def test_same_topic_structure_keeps_steer_across_lengths(self):
        for length in ("short", "medium", "long", "mixedlen"):
            connected = analyse(controlled("connected", length))["by_path"]
            scattered = analyse(controlled("scattered", length))["by_path"]
            mixed = analyse(controlled("mixed", length))["by_path"]
            self.assertTrue(all(e["steer"] == "specific" for e in connected.values()), length)
            self.assertTrue(all(e["steer"] == "general" for e in scattered.values()), length)
            self.assertTrue(all(mixed[f"soft{i}.md"]["steer"] == "specific" for i in range(24)), length)
            self.assertTrue(all(mixed[f"scatter{i}.md"]["steer"] == "general" for i in range(24, 32)), length)

    def test_generic_words_are_not_sent_as_distinctive_terms(self):
        notes = [
            Note("a.md", "Cache the answer. Look through the other notes too."),
            Note("b.md", "Queue the job. Look through the other notes too."),
        ]
        terms = analyse(notes)["by_path"]["a.md"]["terms"]
        self.assertFalse({"too", "other", "through"} & set(terms))

    def test_empty_single_short_and_identical(self):
        self.assertEqual(analyse([])["notes"], 0)
        self.assertEqual(report([]), "0 notes")
        one = analyse([Note("only.md", "Cache invalidation keeps stored answers honest.")])
        self.assertEqual(one["by_path"]["only.md"]["steer"], "general")
        short = analyse(
            [Note("a.md", "Hi."), Note("b.md", "Cache invalidation keeps stored answers honest.")]
        )
        self.assertEqual(short["by_path"]["a.md"]["steer"], "general")
        twins = analyse([Note("a.md", SOFTWARE[0]), Note("b.md", SOFTWARE[0])])
        self.assertEqual(twins["by_path"]["a.md"]["steer"], "specific")
        self.assertEqual(twins["by_path"]["a.md"]["shared"], len(set(words(SOFTWARE[0]))))

    def test_masked_secrets_are_absent_from_terms(self):
        secret = "sk-" + "b" * 20
        note = Note("k.md", f"Rotate the api token {secret} before Friday.")
        other = Note("o.md", "Unrelated cooking notes about bread.")
        terms = analyse([note, other])["by_path"]["k.md"]["terms"]
        self.assertNotIn(secret, terms)
        self.assertFalse(any(secret in t for t in terms))

    def test_non_english_keeps_local_grammar_words(self):
        # The grammar list is English, so French articles stay in the counts.
        self.assertIn("les", words("Les caches et les files"))

    def test_report_explains_steer(self):
        text = report(notes_from(SOFTWARE, "s"), "s0.md")
        self.assertIn("specific", text)
        self.assertIn("nearest notes share", text)
        self.assertIn("content words", text)
        self.assertIn("s0.md", text)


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
        for i, name in enumerate("abcdefghijkl"):
            (self.notes / f"{name}.md").write_text(f"# Note {i}\n")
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

    def test_prompt_carries_steer_and_terms(self):
        for path in self.notes.glob("*.md"):
            path.write_text(SOFTWARE[0] if path.name < "g.md" else SCATTERED[0])
        self.assertEqual(self.run_cli("tag", str(self.notes))[0], 0)
        payload = json.loads(FakeDeepSeek.requests[0][1]["messages"][1]["content"].split("NOTES:\n", 1)[1])
        self.assertTrue(all("steer" in row and "terms" in row for row in payload))
        system = FakeDeepSeek.requests[0][1]["messages"][0]["content"]
        self.assertIn("specific", system)
        self.assertIn("general", system)

    def test_editing_one_note_does_not_resend_the_others(self):
        self.run_cli("tag", str(self.notes))
        sent_before = len(FakeDeepSeek.requests)
        (self.notes / "b.md").write_text(SOFTWARE[1])
        self.run_cli("tag", str(self.notes))
        self.assertEqual(len(FakeDeepSeek.requests), sent_before + 1)
        sent = FakeDeepSeek.requests[-1][1]["messages"][1]["content"]
        self.assertIn("b.md", sent)
        self.assertNotIn("a.md", sent)

    def test_stats_command_needs_no_key(self):
        code, out = self.run_cli("stats", str(self.notes))
        self.assertEqual(code, 0)
        self.assertIn("notes", out)
        self.assertIn("steer", out)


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
