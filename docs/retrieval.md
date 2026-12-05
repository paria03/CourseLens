# Retrieval methods

## Keyword matching

Keyword matching counts how many different words the question and passage share.
For example, "unseen words words" and "Smoothing unseen words" share two words,
so the score is `2.0`. Repeating a word does not increase the score.

We lowercase both texts and split them into word tokens with `\b\w+\b`.
Punctuation separates tokens. Single letters, numbers and underscores are kept.
We keep common words such as "the" and "is", and do not stem words or expand
synonyms. Only the passage's `text` field contributes to the score.

```python
from retrieval import build_retriever

retriever = build_retriever(method="keyword")
matches = retriever.search("Why use smoothing for unseen words?", top_k=3)

for match in matches:
    print(match["score"], match["document"], match["page"])
    print(match["text"])
```

Build once and reuse the retriever. Passage words are prepared when it loads
the CSV. Results are sorted by decreasing score, then by chunk ID for ties.
Blank, punctuation-only and no-overlap questions return no results. `top_k`
must be a positive integer, excluding booleans. Search returns at most that
many positive-score matches.

The result includes the original passage, chunk ID, document, integer page and
float score. Extra columns such as `slide_title`, `section` and `topic` are
preserved when present. They are optional and do not affect ranking. CSV headers
must be nonempty and unique, and every row must have the same number of cells
as the header.
Explicitly blank optional cells are allowed; missing cells, extra cells and
malformed quoting raise `ValueError`. Valid quoted commas/newlines are allowed.
Rebuild
the retriever after changing the corpus; an existing instance keeps its loaded
snapshot. Keyword matching uses only Python's standard library.

This is a simple baseline. It misses synonyms and different word forms, ignores
word order, and gives common words the same weight as distinctive words. Longer
passages have more chances to share words. A high score does not mean the
passage supports an answer, and the score is not a probability.

## TF-IDF

Use `build_retriever(method="tfidf")` for the existing TF-IDF baseline. Its
tokenization, weights, cosine scores and ranking are unchanged by the keyword
implementation. Scores from the two methods use different scales.

## Static word embeddings

Use `build_retriever(method="word_embeddings")` for mean pretrained GloVe
vectors. This is a word-level model: every known word has one fixed vector,
regardless of context. We do not train or fine-tune it on lecture questions.

### Model and setup

- Resource: `glove-wiki-gigaword-50`, the GloVe Wikipedia 2014 + Gigaword 5
  release, with 400,000 uncased words and 50 dimensions.
- File: Gensim's word2vec-text conversion of the released vectors, compressed
  size 69,182,535 bytes (about 66 MiB).
- Fixed file MD5: `c289bc5d7f2f02c6dc9f2f9b67641813`, from the
  [publisher's model catalog](https://github.com/piskvorky/gensim-data/blob/master/list.json).
  This checksum identifies the exact resource; it is not a new trained version.
- Vector license: the catalog lists the
  [Open Data Commons Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/).
  Gensim itself is LGPL-2.1; its license is separate from the vector data.
- Loader: `gensim==4.4.0`, pinned in `requirements-retrieval.txt`.
  [GloVe project](https://nlp.stanford.edu/projects/glove/) ·
  [Gensim resource repository](https://github.com/piskvorky/gensim-data).

Install dependencies and explicitly build the retriever:

```bash
python -m pip install -r requirements.txt
python -c "from retrieval import build_retriever; build_retriever('word_embeddings')"
```

The first build downloads the fixed file to `model_cache/` inside the project.
That folder is ignored by Git. Subsequent builds verify and read the cached
file, so they work offline. Build once and reuse the retriever in the app:
search does not reload weights or recalculate passage vectors. Importing a
module does not download anything. Concurrent downloads use separate temporary
files, verify each checksum and atomically replace the shared cache file.
Download/permission/checksum errors are
reported rather than silently switching methods. If a cache checksum fails,
delete that file and build again. Leave model files out of PRs.

```python
from retrieval import build_retriever

retriever = build_retriever("word_embeddings")
matches = retriever.search("smoothing unseen words", top_k=3)
for match in matches:
    print(match["score"], match["document"], match["page"])
```

### Exact settings and limitations

1. Lowercase and tokenize with `\b\w+\b`, retaining common words, single
   letters, numbers and underscores. Do not stem or expand synonyms.
2. Skip words outside the pretrained vocabulary. Average the raw vectors of
   the remaining word occurrences; repeated words contribute repeatedly.
   Unknown words do not enter the averaging denominator. There is no IDF
   weighting or per-word vector normalization.
3. L2-normalize each mean vector. An empty/all-unknown text or a mean that
   cancels to zero stays a zero vector. A zero-vector question returns no
   matches; zero-vector passages cannot receive positive scores.
4. Rank by cosine similarity (the dot product of the normalized vectors).
   Return positive-score matches, ordered by descending score and then chunk
   ID. Do not require word overlap: distinct known words can have similar
   vectors. The zero cutoff is a ranking policy, not a QA confidence threshold.

Only passage `text` is embedded. Source fields and optional metadata are
preserved without affecting scores. The same strict CSV rules as keyword search
apply: nonempty unique headers, matching row cell counts and valid quoting, with explicitly
blank optional metadata allowed. Invalid CSVs raise `ValueError` before loading
the model. Rebuild after any corpus/model change;
the retriever holds a snapshot. For reproducibility, record the model ID,
file checksum, loader/dependency versions, these settings and corpus hash
alongside official comparison runs.

Averaging loses word order and context, and common words can dominate. Domain
terms, formulas and misspellings can be out of vocabulary. This model might
perform worse than TF-IDF; a semantic similarity score is not evidence that a
passage answers the question. Final accuracy must be measured by Krishna on
the completed frozen corpus, not inferred from the smoke example.

## Checks and evaluation

Each implemented retriever exposes `get_metadata()` for evaluation logging.
See the [configuration contract](interfaces.md#retriever-configuration-metadata)
for its fields and the #12/#13 handoff. The getter reports settings and installed
versions without running another search or changing rankings.

```bash
python -m unittest discover -s tests -p 'test_retrieval*.py' -v
```

Tests use small made-up passages/vectors for scoring, pooling, unknown words,
zero vectors, metadata and cache checks, and compare the TF-IDF adapter with
the existing implementation on development questions. Routine tests do not
download pretrained weights. Do not tune
on the held-out questions or QA evaluation cases. Krishna owns official
benchmark runs and committed result files; final comparisons wait for the
completed corpus freeze in issue #27.
