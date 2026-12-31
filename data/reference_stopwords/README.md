# Reference stopword lists

The `anti-stopword` band is defined as `must-keep` **AND** present in a reference stopword
list. That makes the contents of these files load-bearing: change the list, change which
findings are called anti-stopwords. This directory therefore documents provenance rather
than assuming it.

## `en_nltk.txt`: 198 words

**What it is.** The English stopword list distributed with NLTK
(`nltk_data/corpora/stopwords/english`), byte for byte. NLTK is licensed Apache-2.0, the same
licence as Stopless, so redistribution is straightforward.

**How it got here.** Taken from `packages/corpora/stopwords.zip` in
[nltk/nltk_data](https://github.com/nltk/nltk_data) on 31 December 2026. Until then this
file was a transcription from memory with 179 words. It lacked 19 contractions that NLTK's
file has now: `he'd`, `he'll`, `he's`, `i'd`, `i'll`, `i'm`, `i've`, `it'd`, `it'll`, `she'd`,
`she'll`, `they'd`, `they'll`, `they're`, `they've`, `we'd`, `we'll`, `we're` and `we've`.
A `signal-map.json` says which of the two it used: `"size": 179` or `"size": 198`.

**Verify it yourself, in a clone:**

```bash
curl -sLO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip
unzip -p stopwords.zip stopwords/english | diff - data/reference_stopwords/en_nltk.txt && echo "identical"
```

If that diff is not empty, NLTK has changed its list: please open an issue with the output. Do
not quietly patch your local copy, because anyone reading a `signal-map.json` you publish will
assume this file is what it says it is.

## Words this list does *not* contain

Worth knowing before you read a result, because it changes the bands:

| Word | In `en_nltk.txt`? | Consequence |
|---|---|---|
| `not`, `only`, `before`, `no`, `nor`, `after`, `until`, `while` | yes | can be classified `anti-stopword` |
| `without`, `unless`, `except`, `never`, `neither`, `nothing`, `cannot` | **no** | can only ever reach `must-keep`, however badly their removal hurts |

The second row is not a defect in Stopless, and it is not a defect in NLTK either. It is
the reason `anti-stopword` is defined relative to a *named* list. Larger lists — scikit-learn's
`ENGLISH_STOP_WORDS` (318 entries, BSD-3-Clause) and
[stopwords-iso](https://github.com/stopwords-iso/stopwords-iso) — do contain `without` and
`except`, and would produce more anti-stopwords from the identical measurement.

## Using your own list

```bash
stopless analyze prompts.jsonl --stopword-list ./my_list.txt ...
```

One lowercase word per line; `#` starts a comment; blank lines ignored. The list's
name, size and file name are recorded in `signal-map.json`, so a published result always says
which list produced it. The folder is left out: it would publish your account name.

## Adding a list here

Wanted, and a good first contribution — see `CONTRIBUTING.md`. Requirements: a
redistribution-compatible licence, a stated upstream source, and a reproducible fetch
command in this README so the next person does not have to trust a transcription.
