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

## Sentence transformer

Use `build_retriever(method="sentence_transformer")` for contextual whole-text
embeddings. This is separate from the GloVe baseline: we pass the full text to
the model's tokenizer and encoder instead of averaging independent word vectors.
No training or fine-tuning is performed on lecture questions.

### Model and setup

- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Pinned full revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Output: 384 dimensions; model license: Apache-2.0.
- Library: `sentence-transformers==6.3.0`, in `requirements-retrieval.txt`.
- Backend/device: PyTorch on CPU, float32 weights and embeddings. No GPU is
  required. Remote custom code is disabled and the public model needs no token.
- Sources: [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  and [Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/model.html).

```bash
python -m pip install -r requirements.txt
python -c "from retrieval import build_retriever; build_retriever('sentence_transformer')"
```

The first explicit build downloads the pinned model into
`model_cache/sentence_transformer/`. Imports do not load PyTorch, download weights
or build an index. Reuse a constructed retriever for subsequent questions.
If a local path named `sentence-transformers/all-MiniLM-L6-v2` exists relative
to the working directory, construction raises `ValueError` before loading a
model or reading passage caches. Rename that path to prevent the library from
treating it as a local model instead of the pinned Hub resource.
The loader resolves the full Hub revision with `snapshot_download()` and passes
its absolute snapshot directory to Sentence Transformers with local-only loading.
A relative model directory created after the initial guard cannot override that
snapshot. Only JSON configuration, tokenizer text and safetensors files are
requested; alternative weight formats are not downloaded.
For a cached model on an offline machine, set `HF_HUB_OFFLINE=1` before launching
Python. Missing models, permission/download failures and invalid caches surface
as errors; there is no silent fallback to a different retrieval method.

### Encoding and scoring

Questions and passage texts use the same `encode()` settings: batch size 32,
float32 NumPy output, L2 normalization and an empty prompt. The maximum input
length is 256 model tokens; longer texts are truncated by the tokenizer. Text
is passed as written, with no separate stemming, stopword removal or manual
lowercasing. Tokenization and contextual pooling are defined by the pinned model.

Only passage `text` contributes to embeddings. Source/optional metadata is
retained in results without entering the model. Compute cosine similarity as
the dot product of unit vectors. Return positive scores in decreasing order,
using ascending chunk ID for exact ties. Scores are Python floats, pages are
integers, and `top_k` follows the shared positive-integer contract.

Questions without any letters or numbers (including whitespace, punctuation
and underscore-only questions) return no matches.
An encoded zero vector also returns no matches. Other questions reach the
encoder even without shared keywords; there is no static-word OOV rejection.
A zero-vector passage cannot receive a positive score. A high similarity is
not proof that a passage supports an answer.

### Passage embedding cache

Normalized passage vectors are saved as non-pickle NumPy files under ignored
`model_cache/sentence_embeddings/`. The SHA-256 filename depends on:

- The exact corpus bytes/checksum, including row order and metadata changes.
- Model ID and full revision.
- Absolute-snapshot model-source policy (`absolute_huggingface_snapshot_v2`).
  Caches from both earlier loaders (without a source field or with
  `pinned_huggingface_revision`) are not reused; passage vectors are rebuilt
  once while the model weight cache remains reusable.
- Encoding settings, including input limit, normalization, precision and batch size.
- Relevant installed library versions and loaded vector dimensions.

A matching cache avoids re-encoding passages on the next build. The model still
loads for encoding new questions. Search reuses the model and prepared passage/
vector pairs; it does not reload the model or encode all passages again.
Changing the corpus, model revision, encoding settings or dependency versions
creates a different cache key. Existing retrievers remain snapshots and must
be rebuilt after changes.

Cached arrays are checked for shape, float32 dtype, finite values and unit/zero
norms. An invalid cache raises `ValueError`; delete that cache file and rebuild.
Unique temporary files and atomic replacement prevent partial cache publication
when builds overlap. No weights, embeddings or cache files belong in commits.

`get_metadata()` exposes the fixed model revision, effective encoding settings,
dimensions, package versions and cache key. The evaluator still records corpus
and question hashes separately, as described in the shared metadata contract.

This model can still miss NLP terminology, formulas and intended meaning.
Truncation may drop information near the end of long passages. A functional
smoke check does not establish accuracy; Krishna's final comparisons must use
the completed frozen corpus and approved evaluation splits.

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
benchmark runs and committed result files; final comparisons use the frozen
corpus and approved evaluation splits from issue #27.


## Issue #13 compatibility verification (December 6, 2026)

### Environment and scope

Verified on Python **3.12.14**, macOS 26.2, Apple Silicon, in a newly created
virtual environment installed from `requirements.txt`. The root file includes
`requirements-retrieval.txt`, which contains all three retrieval dependencies;
no additional retrieval dependency was needed. Component owners must coordinate
future app/evaluation requirements with Paria before aggregation for #19.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests -q
```

The verification environment was installed with `uv pip install` and checked with
`uv pip check`: **50 packages compatible; 71 tests passed**. Installed versions
were scikit-learn 1.9.1, gensim 4.4.0, sentence-transformers 6.3.0,
NumPy 2.5.5, SciPy 1.18.1, smart-open 10.0.3, torch 2.15.0,
transformers 5.26.0, tokenizers 0.23.3 and huggingface-hub 2.6.0.
Direct retrieval dependencies are pinned; transitive dependencies may resolve
differently on a later installation. Log actual versions using `get_metadata()`.

The corpus used for final checks was `issue-27-v1`, **91 passages**, SHA-256
`c7d80bd7864e190c85c0261ac03bd38f32c47fbfe9b03f8c1101f15027e19b69`.
This is the corpus announced in the
[freeze handoff](https://github.com/paria03/CourseLens/issues/1#issuecomment-7447771843).
PR #38 separately updates the manifest's freeze status. This verification does
not change corpus files, question files or official result artifacts.

### Shared contract and real-model checks

`tests/test_retrieval_contract.py` checks all four methods together for result
field types, source preservation, finite positive scores, ordering, exact ties,
`top_k`, invalid arguments, blank/punctuation/underscore-only inputs, JSON
configuration metadata and import side effects. Method-specific tests cover
zero vectors, unknown words and cache failures. Routine tests use tiny offline
fixtures and do not fetch pretrained weights.

A separate manual smoke check used the actual pinned GloVe and MiniLM resources
above, with `HF_HUB_OFFLINE=1` after downloading their weights. For each method,
it built the full frozen corpus and searched `smoothing unseen words`,
`term frequency`, `regularisation` and `precision recall`. Result types,
positive finite scores, sorting, source identity and optional fields passed.
A temporary required-columns-only copy of the same corpus produced the same
rankings and scores (within floating-point tolerance). This also confirmed that
`slide_title`, `section` and `topic` do not enter any method's index.

Existing retrievers retained their original source snapshot after the temporary
CSV changed. MiniLM's cache key changed when corpus bytes/metadata changed;
restoring the original bytes reused the original passage cache with passage
encoding disabled to verify the cache hit. The ordinary tests also verify
encoding-setting invalidation, invalid-cache errors and the pinned-Hub loader
policy. A temporary integration with evaluator PR #31 at commit
`3d5f2311bd39a9d9ecce4f80d174210a4af812d9` passed **99 tests**; evaluator
files were not changed or committed here. No held-out or QA evaluation was run,
and no settings were selected from smoke-query scores.

### Historical TF-IDF reproduction

The original baseline was reproduced in a temporary checkout of commit
`81a37d016730a0333076d6c4f6fb232de7d889e2`, using that commit's corpus and
30 development questions. Running its `evaluate_tfidf.py` reproduced the saved
metrics and every prediction row exactly: **Top-1 8/30 (26.7%), Top-3 16/30
(53.3%), vocabulary 1,235**. The current TF-IDF adapter, given those original
inputs, also reproduced these hit counts and vocabulary size.

The historical configuration is lowercase unigram TF-IDF with token pattern
`(?u)\b\w+\b`, no stopword list, smoothed IDF, L2 normalization and no
sublinear term frequency. Only positive similarities are returned; exact ties
use ascending chunk ID. These are historical results, not new frozen-corpus
results: the audited corpus and three development-question wordings changed.
Keep the original artifacts intact, and let the evaluation runner record new
input hashes for the final comparison.

### MiniLM input-window decision

Retain the already declared **256-token** maximum for both questions and
passages. Tokenizing all frozen passages without truncation found **9/91** over
this limit (maximum 415 tokens, including special tokens):

| Chunk | Tokens before truncation |
| --- | ---: |
| L03_p17 | 298 |
| L03_p29 | 315 |
| L03_p38 | 281 |
| L03_p48 | 335 |
| L03_p49 | 299 |
| L03_p52 | 415 |
| L04_p16 | 287 |
| L04_p22 | 296 |
| L04_p31 | 260 |

These passage embeddings omit text beyond the input window. Returned matches
still contain the **complete original passage** for display/QA. This is a
recorded baseline limitation, not an accuracy conclusion. Any later decision
to change the window must update the declared configuration, rebuild embeddings
(the window is part of the cache key), and rerun that method's evaluation with
its effective settings recorded. Do not silently change it after seeing
held-out results.

The #35 re-review fix was checked with the real pinned model offline: a local
model directory created during import did not override the absolute snapshot,
and a second build reused its passage cache. Both previous loader cache
fingerprints are invalidated; the shared suite now includes these regressions.
