"""Tag notes with a cheap LLM and search them without embeddings."""

import argparse
import json
import sys
from pathlib import Path

from hold_my_context.corpus import report
from hold_my_context.evaluate import compare
from hold_my_context.llm import DeepSeek, LLMError
from hold_my_context.map_search import map_report, map_search
from hold_my_context.notes import read_notes
from hold_my_context.search import search, tfidf
from hold_my_context.sqlite_search import sqlite_search
from hold_my_context.tagger import clean_tag, files_by_tag, load_index, save_index, tag_counts, tag_notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hold-my-context", description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("index.json"), help="index file")
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag", help="tag new and changed notes (sends them to DeepSeek)")
    find = commands.add_parser("search", help="search the notes (local, except --map)")
    find.add_argument("question")
    rank = find.add_mutually_exclusive_group()
    rank.add_argument("--tfidf", action="store_true", help="rank with tf-idf: rare words count more")
    rank.add_argument("--sqlite", action="store_true", help="rank with SQLite FTS5 and BM25")
    rank.add_argument(
        "--map",
        action="store_true",
        help="pick from a title map with one model call, then merge with SQLite",
    )
    find.add_argument("--full", action="store_true", help="with --sqlite or --map, re-read every note")
    find.add_argument("--limit", type=int, default=5)
    check = commands.add_parser("eval", help="compare search with and without tags (local, except --map)")
    check.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    check.add_argument(
        "--map",
        action="store_true",
        help="also score note-map search (one model call per question)",
    )
    show = commands.add_parser("tags", help="list all tags, or the notes that have one tag (local)")
    show.add_argument("name", nargs="?")
    stats = commands.add_parser("stats", help="show closest notes for tagging (local)")
    stats.add_argument("folder", type=Path)
    stats.add_argument("note", nargs="?")
    atlas = commands.add_parser("map", help="print the note map and its approximate size (local)")
    for command in (tag, find, check, atlas):
        command.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    try:
        index = load_index(args.index)
        if args.command == "tags":
            files = files_by_tag(index)
            if args.name:
                found = files.get(clean_tag(args.name), [])
                print("\n".join(found) or f"no notes tagged {args.name}")
            else:
                for name, paths in sorted(files.items(), key=lambda item: (-len(item[1]), item[0])):
                    print(f"{len(paths):>3}  {name}")
            return 0
        folder = args.folder.expanduser()
        if args.command == "search" and args.sqlite:
            if not folder.is_dir():
                raise ValueError(f"not a folder: {folder}")
            notes = []
        else:
            notes = read_notes(folder)
        if args.command == "stats":
            print(report(notes, args.note))
            return 0
        if args.command == "map":
            print(map_report(notes, index))
            return 0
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
        if not index["notes"] and not (args.command == "search" and args.map):
            print("No tags yet, run `tag` first. Searching note text only.", file=sys.stderr)
        if args.command == "search":
            if args.full and not (args.sqlite or args.map):
                raise ValueError("--full only applies to --sqlite or --map")
            if args.map:
                result = map_search(
                    notes,
                    args.question,
                    index,
                    args.limit,
                    folder=folder,
                    home=args.index.expanduser().parent,
                    full=args.full,
                )
                hits = result.hits
                if result.used_model:
                    print(f"tokens: {result.tokens_in} in, {result.tokens_out} out", file=sys.stderr)
            elif args.sqlite:
                hits = sqlite_search(
                    None,
                    args.question,
                    index,
                    args.limit,
                    folder=folder,
                    home=args.index.expanduser().parent,
                    full=args.full,
                )
            else:
                hits = (tfidf if args.tfidf else search)(notes, args.question, index, args.limit)
            for hit in hits:
                summary = index["notes"].get(hit.path, {}).get("summary", "")
                print(f"{hit.score:>3}  {hit.path}  {summary}")
        else:
            print(
                compare(
                    notes,
                    index,
                    json.loads(args.questions.read_text(encoding="utf-8")),
                    folder=args.folder.expanduser(),
                    home=args.index.expanduser().parent,
                    use_map=args.map,
                )
            )
        return 0
    except (LLMError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
