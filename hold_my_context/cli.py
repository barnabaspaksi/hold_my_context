"""Tag notes with a cheap LLM and search them without embeddings."""

import argparse
import json
import sys
from pathlib import Path

from hold_my_context.evaluate import compare
from hold_my_context.llm import DeepSeek, LLMError
from hold_my_context.notes import read_notes
from hold_my_context.search import search
from hold_my_context.tagger import load_index, save_index, tag_counts, tag_notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hold-my-context", description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("index.json"), help="index file")
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag", help="tag new and changed notes (sends them to DeepSeek)")
    find = commands.add_parser("search", help="search the notes (local)")
    find.add_argument("question")
    check = commands.add_parser("eval", help="compare search with and without tags (local)")
    check.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    for command in (tag, find, check):
        command.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    try:
        notes = read_notes(args.folder.expanduser())
        index = load_index(args.index)
        if args.command == "tag":
            llm = DeepSeek()
            failed = tag_notes(notes, index, llm, lambda i: save_index(args.index, i))
            counts = tag_counts(index)
            print(f"{len(counts)} different tags, {sum(n == 1 for n in counts.values())} used only once")
            print("most used: " + ", ".join(f"{t} ({n})" for t, n in counts.most_common(15)))
            print(f"tokens: {llm.tokens_in} in, {llm.tokens_out} out")
            if failed:
                print("not tagged: " + ", ".join(failed), file=sys.stderr)
                return 1
            return 0
        if not index["notes"]:
            print("No tags yet, run `tag` first. Using plain keyword search.", file=sys.stderr)
        if args.command == "search":
            for hit in search(notes, args.question, index):
                summary = index["notes"].get(hit.path, {}).get("summary", "")
                print(f"{hit.score:>3}  {hit.path}  {summary}")
        else:
            print(compare(notes, index, json.loads(args.questions.read_text(encoding="utf-8"))))
        return 0
    except (LLMError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
