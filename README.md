# hold_my_context

Document context and search for [hold-my-horses](https://github.com/barnabaspaksi/hold-my-horses).

First step: **tagging**. A cheap model gives each note 3-5 tags, a one-line summary and a few synonyms.
They go into `index.json`; the notes are never edited. Keyword search then also finds notes that use
different words than the question. No embeddings, no vector database, no dependencies beyond Python 3.13.

```bash
cp .env.example .env      # then set DEEPSEEK_API_KEY
NOTES=../hold-my-horses/src/coach/demo/vault
python3 -m hold_my_context tag "$NOTES"                                # sends the notes to DeepSeek
python3 -m hold_my_context search "why is my data outdated" "$NOTES"   # local
python3 -m hold_my_context tags                                        # local: all tags
python3 -m hold_my_context tags caching                                # local: notes with this tag
python3 -m hold_my_context stats "$NOTES"                              # local: steering, no model
python3 -m hold_my_context eval "$NOTES"                               # local: compares the ways to search
python3 -m unittest discover tests                                     # offline
```

- `index.json` works both ways: `notes` maps each file to its tags, `tags` maps each tag to its files.
- Before tagging, local word counts steer each note: neighbours that share several content words get a
  request for narrower tags, unrelated notes may keep broader ones. `stats` shows the shared-word
  count and the distinctive terms. The count is used because a percentage overlap shrinks on short notes.
- Grammar and other generic English words are dropped from notes and questions. Two-letter acronyms stay
  when capitals look deliberate (`HR`, `IT`); lowercase `it` is ignored. The list is English only.
- `search --tfidf --limit 100` pre-screens with tf-idf: rare words count more, and a tag that every note
  has counts nothing. It still only matches words, so synonyms have to come from the index.
- Only new and changed notes are sent again. Ten notes go into one request. Neighbour statistics can
  shift after an edit, but unchanged notes keep their tags until the note or the prompt changes.
- Tags already in use are shown to the model, so it reuses them instead of inventing near-duplicates.
- Common key formats are masked before sending, but do not rely on that: everything else in the
  folder's `.md` files goes to the provider. `index.json` is gitignored because it describes the notes.
- `eval/questions.json` was written before any tags existed. The questions are for the demo vault, and
  most deliberately avoid the note's own wording, so plain search looks worse here than in normal use.

Not built yet: compacting context, and letting the model pick notes from the summaries.
