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
python3 -m hold_my_context map "$NOTES"                                 # local: title map and size
python3 -m hold_my_context search --map "why is my data outdated" "$NOTES"  # one DeepSeek call
python3 -m hold_my_context tags                                        # local: all tags
python3 -m hold_my_context tags caching                                # local: notes with this tag
python3 -m hold_my_context stats "$NOTES"                              # local: closest notes, no model
python3 -m hold_my_context eval "$NOTES"                               # local: compares the ways to search
python3 -m hold_my_context eval --map "$NOTES"                         # adds map search, one call per question
python3 -m unittest discover tests                                     # offline
```

- `index.json` works both ways: `notes` maps each file to its tags, `tags` maps each tag to its files.
- Before tagging, each note is shown its closest notes in the folder, ranked by tf-idf cosine, with
  those notes' titles and any tags they already have. The model is asked to separate the note from
  related neighbours, and to use broader tags when the closest notes are not really related.
  `stats` prints the same neighbour lists. Closest is not a claim that the notes share a topic.
- Grammar and other generic English words are dropped from notes and questions. Two-letter acronyms stay
  when capitals look deliberate (`HR`, `IT`); lowercase `it` is ignored. The list is English only.
- `search --tfidf --limit 100` pre-screens with tf-idf: rare words count more, and a tag that every note
  has counts nothing. It still only matches words, so synonyms have to come from the index.
- `search --sqlite` ranks with SQLite FTS5 and BM25. It stats the folder and re-reads only notes that
  look new or changed; `--full` re-reads every note. The index lives in `.hold_my_context/` next to
  `index.json` and is gitignored because it stores note text. Each notes folder has its own database.
  Delete that directory to rebuild.
- `map` prints one short line per note: path, title, and tags when `index.json` has them. `search --map`
  sends that map and the question to DeepSeek, then merges the model's picks with SQLite hits by
  reciprocal rank (a note scores `1/(60+rank)` in each list). Titles, tags, paths and the question are
  masked with the same key patterns as note text. Note bodies are not sent. Above 1,000 notes the
  model is not called and SQLite is used alone; the map command still lists every note. If the call
  fails or no key is set, search says so and falls back to SQLite. Other search flags stay local.
- Only new and changed notes are sent again. Ten notes go into one request, in path order. A neighbour's
  tags are included only if that neighbour is already tagged, so later notes see more neighbour tags
  than earlier ones. Unchanged notes are not sent again when a neighbour or its tags change, so their
  tags can lag behind the collection.
- Common key formats are masked in note text, neighbour titles and neighbour tags before sending, but
  do not rely on that: the rest of those fields goes to the provider. `index.json` is gitignored
  because it describes the notes.
- `eval/questions.json` was written before any tags existed. The questions are about the notes
  in `eval/vault` (copied from hold-my-horses, `src/coach/demo/vault`), and `expect` lists the notes that
  search should find. Most deliberately avoid the note's own wording, so plain search looks worse here than in normal use.

DeepSeek caches repeated prompt prefixes on a best-effort basis
([context caching](https://api-docs.deepseek.com/guides/kv_cache/)). The map prompt keeps the
instructions and the map first and the question last, so a later question on the same map can share
that prefix. Cache hits are not guaranteed.

Not built yet: compacting context, answer generation, and a two-step map that sends tags first and
titles second when a collection is too large for one map.
