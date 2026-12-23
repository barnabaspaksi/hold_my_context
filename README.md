# hold_my_context

Document context and search for [hold-my-horses](https://github.com/barnabaspaksi/hold-my-horses).

First step: **tagging**. A cheap model gives each note 3-5 tags, a one-line summary and a few synonyms.
They go into `index.json`; the notes are never edited. Keyword search then also finds notes that use
different words than the question. No embeddings, no vector database, no dependencies beyond Python 3.13.

```bash
cp .env.example .env      # then set DEEPSEEK_API_KEY
NOTES=eval/vault          # 100 demo notes, or any folder with .md files
python3 -m hold_my_context tag "$NOTES"                                # sends the notes to DeepSeek
python3 -m hold_my_context search "why is my data outdated" "$NOTES"   # local
python3 -m hold_my_context search --sqlite "why is my data outdated" "$NOTES"
python3 -m hold_my_context search --sqlite --full "why is my data outdated" "$NOTES"
python3 -m hold_my_context tags                                        # local: all tags
python3 -m hold_my_context tags caching                                # local: notes with this tag
python3 -m hold_my_context eval "$NOTES"                               # local: compares the ways to search
python3 -m unittest discover tests                                     # offline
```

- `index.json` works both ways: `notes` maps each file to its tags, `tags` maps each tag to its files.
- `search --tfidf --limit 100` pre-screens with tf-idf: rare words count more, and a tag that every note
  has counts nothing. It still only matches words, so synonyms have to come from the index.
- `search --sqlite` ranks with SQLite FTS5 and BM25. It stats the folder and re-reads only notes that
  look new or changed; `--full` re-reads every note. The index lives in `.hold_my_context/` next to
  `index.json` and is gitignored because it stores note text. Each notes folder has its own database.
  Delete that directory to rebuild.
- Only new and changed notes are sent again. Ten notes go into one request.
- Tags already in use are shown to the model, so it reuses them instead of inventing near-duplicates.
- Common key formats are masked before sending, but do not rely on that: everything else in the
  folder's `.md` files goes to the provider. `index.json` is gitignored because it describes the notes.
- `eval/questions.json` was written before any tags existed. The questions are about the notes
  in `eval/vault` (copied from hold-my-horses, `src/coach/demo/vault`), and `expect` lists the notes that
  search should find. Most deliberately avoid the note's own wording, so plain search looks worse here than in normal use.

Not built yet: compacting context, and letting the model pick notes from the summaries.
