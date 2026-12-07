# Issue #15 frozen retrieval comparison

On December 6, 2026, the shared evaluator ran four methods on the 91-chunk
`issue-27-v1` corpus. The same corpus bytes and method settings were used
for the 30 development and 20 held-out questions. The 11 fixed-passage QA
cases were excluded. Top-1 and Top-3 count an exact match to the question's
gold chunk at rank 1 or within ranks 1–3, respectively.
[Evaluation plan](../docs/evaluation_plan.md) · [Dataset manifest](../docs/data_manifest.json) · [Run manifest](issue-15-manifest.json)

## Development

### Overall

| Method | Top-1 | Top-3 |
| --- | ---: | ---: |
| Keyword | 10/30 (33.3%) | 16/30 (53.3%) |
| TF-IDF | 11/30 (36.7%) | 17/30 (56.7%) |
| GloVe | 6/30 (20.0%) | 11/30 (36.7%) |
| MiniLM | 15/30 (50.0%) | 20/30 (66.7%) |

### Question wording

| Method | Direct Top-1 | Direct Top-3 | Paraphrased Top-1 | Paraphrased Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 7/15 (46.7%) | 12/15 (80.0%) | 3/15 (20.0%) | 4/15 (26.7%) |
| TF-IDF | 7/15 (46.7%) | 12/15 (80.0%) | 4/15 (26.7%) | 5/15 (33.3%) |
| GloVe | 4/15 (26.7%) | 5/15 (33.3%) | 2/15 (13.3%) | 6/15 (40.0%) |
| MiniLM | 10/15 (66.7%) | 13/15 (86.7%) | 5/15 (33.3%) | 7/15 (46.7%) |

### Lecture

| Method | Lecture 3 Top-1 | Lecture 3 Top-3 | Lecture 4 Top-1 | Lecture 4 Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 5/15 (33.3%) | 7/15 (46.7%) | 5/15 (33.3%) | 9/15 (60.0%) |
| TF-IDF | 5/15 (33.3%) | 8/15 (53.3%) | 6/15 (40.0%) | 9/15 (60.0%) |
| GloVe | 4/15 (26.7%) | 5/15 (33.3%) | 2/15 (13.3%) | 6/15 (40.0%) |
| MiniLM | 5/15 (33.3%) | 9/15 (60.0%) | 10/15 (66.7%) | 11/15 (73.3%) |

MiniLM led overall with 15 Top-1 hits and 20 Top-3 hits. It also led both
paraphrased measures (5/15 and 7/15). TF-IDF and keyword were one hit apart
on each overall measure. GloVe had the lowest overall results, though its
paraphrased Top-3 count (6/15) was one higher than TF-IDF's.

## Held-out

### Overall

| Method | Top-1 | Top-3 |
| --- | ---: | ---: |
| Keyword | 6/20 (30.0%) | 8/20 (40.0%) |
| TF-IDF | 7/20 (35.0%) | 11/20 (55.0%) |
| GloVe | 2/20 (10.0%) | 3/20 (15.0%) |
| MiniLM | 8/20 (40.0%) | 10/20 (50.0%) |

### Question wording

| Method | Direct Top-1 | Direct Top-3 | Paraphrased Top-1 | Paraphrased Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 4/10 (40.0%) | 6/10 (60.0%) | 2/10 (20.0%) | 2/10 (20.0%) |
| TF-IDF | 4/10 (40.0%) | 7/10 (70.0%) | 3/10 (30.0%) | 4/10 (40.0%) |
| GloVe | 0/10 (0.0%) | 0/10 (0.0%) | 2/10 (20.0%) | 3/10 (30.0%) |
| MiniLM | 7/10 (70.0%) | 8/10 (80.0%) | 1/10 (10.0%) | 2/10 (20.0%) |

### Lecture

| Method | Lecture 3 Top-1 | Lecture 3 Top-3 | Lecture 4 Top-1 | Lecture 4 Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 3/10 (30.0%) | 4/10 (40.0%) | 3/10 (30.0%) | 4/10 (40.0%) |
| TF-IDF | 3/10 (30.0%) | 5/10 (50.0%) | 4/10 (40.0%) | 6/10 (60.0%) |
| GloVe | 1/10 (10.0%) | 1/10 (10.0%) | 1/10 (10.0%) | 2/10 (20.0%) |
| MiniLM | 4/10 (40.0%) | 4/10 (40.0%) | 4/10 (40.0%) | 6/10 (60.0%) |

The overall lead depended on how many results the student checked. MiniLM
led Top-1 with 8/20. TF-IDF led Top-3 with 11/20, one hit ahead of MiniLM.
MiniLM had the most direct hits at both cutoffs (7/10 and 8/10). TF-IDF had
the most paraphrased hits (3/10 and 4/10) and led Lecture 3 at Top-3. TF-IDF
and MiniLM tied at Lecture 4 Top-3 (6/10). GloVe retrieved three passages
for every held-out question and missed the gold chunk in the first three
ranks for all 10 direct questions. All four methods completed both runs.

## Reproducing the runs

The branch matched GitHub `main` at
`1de8c83f3f585af40ab1c81d5518568423356366`. Both evaluator invocations recorded
`dirty: false`. Between runs the already-published development directory
was moved into the ignored model cache, then restored after the held-out
run. This kept the held-out invocation's worktree clean and preserved
the original files. The commands used the existing Issue #13 CPython 3.12.14
environment and a local copy of the pinned resources. The direct retrieval
pins were scikit-learn 1.9.1, Gensim 4.4.0 and Sentence Transformers 6.3.0.
[Code revision](https://github.com/paria03/CourseLens/commit/1de8c83f3f585af40ab1c81d5518568423356366) · [Retrieval setup](../docs/retrieval.md) · [Compatibility sign-off](https://github.com/paria03/CourseLens/pull/39)

From the repository root, activate the compatible environment and have the pinned
GloVe and MiniLM resources in the ignored model cache before running offline.
Use fresh run IDs on a repeat. The manifest records the installed dependency
versions, pinned model identities, exact commands and input/output hashes.

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m evaluation --methods keyword tfidf word_embeddings sentence_transformer --split development --run-id issue-15-dev
python -m evaluation --methods keyword tfidf word_embeddings sentence_transformer --split heldout --run-id issue-15-heldout
```

| Split | Method | Rankings | Metrics | Configuration |
| --- | --- | --- | --- | --- |
| Development | Keyword | [CSV](issue-15-dev/development/keyword/predictions.csv) | [JSON](issue-15-dev/development/keyword/metrics.json) | [JSON](issue-15-dev/development/keyword/metadata.json) |
| Development | TF-IDF | [CSV](issue-15-dev/development/tfidf/predictions.csv) | [JSON](issue-15-dev/development/tfidf/metrics.json) | [JSON](issue-15-dev/development/tfidf/metadata.json) |
| Development | GloVe | [CSV](issue-15-dev/development/word_embeddings/predictions.csv) | [JSON](issue-15-dev/development/word_embeddings/metrics.json) | [JSON](issue-15-dev/development/word_embeddings/metadata.json) |
| Development | MiniLM | [CSV](issue-15-dev/development/sentence_transformer/predictions.csv) | [JSON](issue-15-dev/development/sentence_transformer/metrics.json) | [JSON](issue-15-dev/development/sentence_transformer/metadata.json) |
| Held-out | Keyword | [CSV](issue-15-heldout/heldout/keyword/predictions.csv) | [JSON](issue-15-heldout/heldout/keyword/metrics.json) | [JSON](issue-15-heldout/heldout/keyword/metadata.json) |
| Held-out | TF-IDF | [CSV](issue-15-heldout/heldout/tfidf/predictions.csv) | [JSON](issue-15-heldout/heldout/tfidf/metrics.json) | [JSON](issue-15-heldout/heldout/tfidf/metadata.json) |
| Held-out | GloVe | [CSV](issue-15-heldout/heldout/word_embeddings/predictions.csv) | [JSON](issue-15-heldout/heldout/word_embeddings/metrics.json) | [JSON](issue-15-heldout/heldout/word_embeddings/metadata.json) |
| Held-out | MiniLM | [CSV](issue-15-heldout/heldout/sentence_transformer/predictions.csv) | [JSON](issue-15-heldout/heldout/sentence_transformer/metrics.json) | [JSON](issue-15-heldout/heldout/sentence_transformer/metadata.json) |

## Validation

- [x] Confirmed the reviewed, announced `issue-27-v1` freeze and verified all four dataset hashes and row counts.
- [x] Built all four retrievers using the pinned dependencies and verified the configuration before scoring. The configurations matched all eight saved metadata files.
- [x] Ran both official split commands and checked all 24 output files. Independently read the 200 saved prediction rows, matched them to frozen labels, and recomputed Top-1 and Top-3 from the ranked IDs. Hit flags, counts and accuracy fractions matched every overall, wording and lecture group.
- [x] Checked all eight metadata files for complete parameters, installed dependency versions, pinned model identities, exact input hashes, and the same clean Git commit.
- [x] Compared both historical TF-IDF files byte for byte with the original revision `81a37d0`. All tracked files match the evaluation revision.
- [x] Measured index construction and query times separately with cached weights on the same machine.
- [x] Ran the repository test suite and dependency checks. `python -B -m unittest discover -s tests -q` passed 101 tests. `uv --no-cache pip check --python "$(command -v python)"` checked 50 compatible packages.
- [x] Kept both splits separate, kept QA outside retrieval scoring, and retained the fixed settings after viewing results. The held-out scores are now observed.

## Timing

Single-machine measurements on an Apple M1 MacBook Pro with 8 CPU cores,
16 GiB RAM and macOS 26.6.2. Each row began in a fresh Python process.
Construction includes model/library loading and index creation or passage
cache loading. The cold MiniLM row encoded the 91 passages; the warm MiniLM
row reused the resulting passage cache and loaded the model again. Both
official runs used that warm passage cache. Model files were already local,
and downloads were outside the timing window.

First query is one call on the newly constructed retriever. Warm median
uses 32 `search(top_k=3)` calls after that first call, repeating four smoke
queries. Timings include query preprocessing and ranking. The operating
system's file cache was uncontrolled. These are indicative measurements from
one machine.

| Method | Build condition | Construction (s) | First query (ms) | Warm query median (ms) |
| --- | --- | ---: | ---: | ---: |
| Keyword | Built in process | 0.004 | 0.028 | 0.015 |
| TF-IDF | Built in process | 2.295 | 1.689 | 0.477 |
| GloVe | Built in process | 15.554 | 0.221 | 0.071 |
| MiniLM | Cold passage cache | 11.717 | 7.089 | 5.508 |
| MiniLM | Warm passage cache | 9.094 | 10.514 | 5.276 |

## Limitations

One held-out question changes an overall score by 5 percentage points or a
subgroup score by 10 points. All results use two lectures and one gold chunk
per question. A related or supporting slide with a different chunk ID is
scored as a miss. MiniLM uses its pinned 256-token input window. Detailed
passage-level analysis and figures belong to Issue #17.
[Retrieval settings](../docs/retrieval.md#minilm-input-window-decision) · [Issue #17](https://github.com/paria03/CourseLens/issues/17)
