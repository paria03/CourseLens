# Shared interfaces

This is the contract for Paria's retrieval code, Krishna's evaluator and
Angelina's app. Coordinate changes in issue #1 before changing these signatures
or fields. The initial implementation is tracked in issue #3.

## Search lecture passages

```python
from retrieval import available_methods, build_retriever

print(available_methods())  # ["keyword", "tfidf", "word_embeddings", "sentence_transformer"]
retriever = build_retriever(method="tfidf")
matches = retriever.search("Why do we use smoothing?", top_k=3)

for match in matches:
    print(match["document"], match["page"], match["text"])
```

Build the retriever once and reuse it for subsequent questions. Only passage
text enters the index. Question labels, source names, page numbers and word
counts do not contribute to the similarity score. No evaluation questions are
used to fit the vocabulary or IDF.

### Method names and availability

| Method ID | Status |
|---|---|
| `keyword` | Implemented using distinct word overlap; see [retrieval settings](retrieval.md) |
| `tfidf` | Implemented using the existing baseline |
| `word_embeddings` | Implemented using mean GloVe vectors; see [retrieval settings](retrieval.md#static-word-embeddings) |
| `sentence_transformer` | Implemented using pinned MiniLM sentence embeddings; see [retrieval settings](retrieval.md#sentence-transformer) |

`available_methods()` returns a fresh list of implemented method IDs only.
The UI should build its choices from this list. It will eventually contain
all four methods; it must never advertise a placeholder as a working method.

`build_retriever(method="tfidf", chunks_path=None)` returns an object with
`search(question, top_k=3)`. An unknown method raises `ValueError`. A reserved
but unfinished method raises `NotImplementedError`. Check availability rather
than silently substituting a different model.

### Corpus paths and validation

`chunks_path` accepts a string or `pathlib.Path`. If omitted, it points to
`data/chunks.csv` relative to the project, even when the caller runs elsewhere.
An explicitly supplied relative path is relative to the caller's working
directory.

The CSV requires `chunk_id`, `text`, `document` and `page` columns. Extra columns
such as `n_words` are allowed and retained. IDs must be nonempty and unique,
text and source document must be nonempty, and page must be a positive integer.
Invalid data raises `ValueError`. TF-IDF also raises `ValueError` for a corpus
without a usable vocabulary.
Missing/unreadable files raise the normal `FileNotFoundError`/`OSError`.

### Match fields

`search()` returns a list of dictionaries with these required fields:

| Field | Python type | Meaning |
|---|---|---|
| `chunk_id` | `str` | Stable passage ID, for example `L03_p15` |
| `text` | `str` | Original passage text |
| `document` | `str` | Source document name |
| `page` | `int` | One-based source page number |
| `score` | `float` | This method's similarity score |

Extra metadata is permitted. Scores are not answer-confidence probabilities
and must not be compared against one global cutoff across retrieval methods.

Results contain at most `top_k` matches, ordered by descending score. Exact
ties use ascending `chunk_id`. The initial TF-IDF adapter excludes zero-score
matches and returns an empty list for blank questions or questions containing
no vocabulary terms. It does not decide whether a matching passage is sufficient
to answer the question.

`question` must be a string; otherwise search raises `TypeError`. `top_k` must
be a positive Python integer (not a boolean); otherwise it raises `ValueError`.
If `top_k` exceeds the corpus size, return the available matches without padding.
Callers should treat returned dictionaries as result data, not modify the index.

Future dense retrievers must specify their own zero-information behavior.
Lack of shared keywords alone is not a reason to reject a semantic match.

### Lifecycle and compatibility

Importing `retrieval` or `retrievers` does not build an index, import model
libraries, download models, call a provider, run an evaluation or launch the app.
Model libraries load when `build_retriever()` is called. Future implementations
must follow that pattern and keep weights in an ignored cache.

The TF-IDF adapter reuses `build_index()` and `search()` from
`tfidf_retrieval.py`. It preserves preprocessing, cosine scores and ranking,
including single-character word tokens and retained stopwords. It normalizes
page metadata to integers for the shared API. The original search and evaluation
CLIs remain available with their original behavior.

Krishna owns data and its freeze/checksums. Any later corpus correction must be
versioned and all affected comparisons rerun. Rebuild an existing retriever
after a corpus change; it is a snapshot, not a live view of the CSV.

## Retriever configuration metadata

Every implemented retriever provides `get_metadata()` after construction:

```python
retriever = build_retriever("tfidf")
info = retriever.get_metadata()
```

The result is a fresh JSON-serializable dictionary with exactly these fields:

| Field | Contents |
|---|---|
| `method` | The shared method ID |
| `retrieval_parameters` | Actual tokenization, scoring, pooling/normalization, OOV/zero-information policy, score filtering and tie order, as applicable |
| `model_id` | Pretrained resource name, or `None` for keyword/TF-IDF |
| `model_revision` | Immutable model revision or verified resource checksum, or `None` for keyword/TF-IDF |
| `dependency_versions` | Relevant installed library versions as strings; keyword returns `{}` |

Values use ordinary Python JSON types, with finite numbers. No classes, NumPy
scalars, weights, paths, API keys or credentials are included. Editing a returned
dictionary must not change the retriever or later metadata calls.

- Keyword reports distinct-word overlap and the normalization used by its
  tokenizer. It uses only the standard library; the runner records Python.
- TF-IDF reads effective settings from its fitted vectorizer, including the
  token pattern, IDF/TF switches, normalization, n-gram range, dtype, feature
  limits and fitted vocabulary size. It records scikit-learn, NumPy and SciPy
  versions. The fitted vocabulary and weights remain in the retriever.
- Word embeddings report the loaded vector dimensions and the mean/normalization
  policy. The resource is `glove-wiki-gigaword-50`, identified by verified checksum
  `md5:c289bc5d7f2f02c6dc9f2f9b67641813`. The model identity is retained at build
  time; versions cover Gensim, NumPy, SciPy and smart-open.
- The sentence transformer reports its pinned full model revision, loaded
  dimensions, encoding settings and passage-cache key. Versions cover Sentence
  Transformers, PyTorch, Transformers, Tokenizers, Hugging Face Hub and NumPy.

Calling the getter does not rebuild, download, fit or search. It reads package
versions from installed distribution metadata; missing package metadata raises
`importlib.metadata.PackageNotFoundError` instead of inventing a version.

Paria owns the getters and retrieval-contract tests under #13. Krishna owns
calling the method and validating/saving its output under #12. The evaluator
continues to record corpus/question hashes, code revision, Python version and
evaluation `top_k` separately. Only mark a run's configuration complete after
the required metadata has been validated; `None` model fields are valid for
keyword/TF-IDF. The metadata handoff can finish before full #13 sign-off, which
still waits for #8 and #27.

This configuration metadata is separate from the optional `slide_title`,
`section` and `topic` passage fields used for display and clarification. Only
passage text enters retrieval by default.

## Grounded answers

This specifies Angelina's planned QA interface, not an implemented function in
this scaffold. Angelina will document the module import, provider configuration
and any agreed refinements in `docs/app.md`.

```python
answer_question(question, passages, history=None)
# Returns:
{
    "status": "answered",  # or "insufficient_evidence" or "error"
    "answer": "A concise explanation using the supplied passages.",
    "sources": [
        {"chunk_id": "L03_p15", "document": "03 - Language Models.pdf", "page": 15}
    ],
}
```

- The caller supplies `question: str` and `passages: list[dict]` from retrieval.
  QA does not secretly change methods, corpora or search the web.
- Every returned source must identify a supplied passage with matching
  `chunk_id`, `document` and integer `page`. Validate this in code.
- For `insufficient_evidence`, return an explanatory message and an empty source
  list. Empty or merely related passages must not trigger invented answers.
- For `error`, return a clear failure message and empty source list. Distinguish
  provider failure from insufficient evidence. Never return credentials in errors.
- Core QA is stateless with `history=None`. Optional history must be bounded,
  session-local and grounded. Its detailed schema must be agreed before use.
- Retrieval similarity does not prove factual support. Evaluate answer support
  and refusal behavior separately from Top-1 and Top-3 retrieval accuracy.

## Local checks

From the repository folder after installing `requirements.txt`:

```bash
python -m unittest discover -s tests -p 'test_retrieval*.py' -v
python tfidf_retrieval.py "Why do we use smoothing?"
```

The compatibility test checks all existing evaluation questions without writing
benchmark outputs. The existing evaluation command writes results files, so
Krishna should run official benchmarks and commit their outputs.
