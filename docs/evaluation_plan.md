# CourseLens — Dataset and Evaluation Plan

CourseLens is a study assistant that takes a student's question in plain language and retrieves the lecture material that answers it. This document describes the data we evaluate on, how we measure retrieval quality, and the initial results from our TF-IDF baseline.

## 1. Dataset Overview

The dataset covers two lectures from our NLP course:

- **Lecture 3:** `03 - Language Models.pdf` (language models, smoothing, perplexity)
- **Lecture 4:** `04 - Statistical Task Classification.pdf` (Naive Bayes, TF-IDF, logistic regression, evaluating classifiers)

The dataset has one chunk per included slide and one primary gold chunk per
retrieval question. The [corpus audit](data_review.md) explains the slide
selection and transcription decisions. The team reviewed, merged and announced
`issue-27-v1` as the frozen corpus for final comparisons. It contains 91
chunks, with formula and visual descriptions and optional slide metadata.
The update preserved chunk IDs, source references and gold labels. The
[data manifest](data_manifest.json) records the version, counts and hashes.
[Issue #27 corpus audit](https://github.com/paria03/CourseLens/pull/36) · [Freeze announcement](https://github.com/paria03/CourseLens/issues/1#issuecomment-7447771843) · [Manifest freeze update](https://github.com/paria03/CourseLens/pull/38)

## 2. Dataset Structure

**`data/chunks.csv`**: the searchable lecture chunks.

| Column | Contents |
|---|---|
| `chunk_id` | Unique ID built from lecture and slide, e.g. `L03_p15` = Lecture 3, slide 15 |
| `text` | Searchable slide text, with verified equations and descriptions where needed |
| `document` | Source PDF file name |
| `page` | Slide number in the PDF |
| `n_words` | Whitespace-delimited count, computed with `len(text.split())` |
| `slide_title`, `section`, `topic` | Optional source and topic metadata for display and clarification. Retrieval indexes `text`. |

The two retrieval question files share a schema.

- `data/questions.csv` holds the 30 development questions used for the
  historical baseline and ongoing development.
- `data/questions_heldout.csv` holds the 20 approved answerable questions for
  the separate held-out retrieval evaluation.

| Column | Contents |
|---|---|
| `question_id` | `Q01` to `Q30` for development and `H01` to `H20` for held-out |
| `question` | The student-style question |
| `question_type` | `direct` or `paraphrased` (see section 3) |
| `document` | Lecture PDF that answers the question |
| `page` | Slide that answers the question |
| `correct_chunk_id` | The `chunk_id` from `chunks.csv` that answers the question |

The [question review](question_review.md) records the original evidence and
alternatives for both splits. The [Issue #27 evidence recheck](data_review.md#evaluation-evidence-and-freeze)
records their status against the frozen corpus. `data/qa_cases.csv` is a
fixed-passage QA dataset with its own schema and scoring in section 7.

## 3. Question Types

- **Direct** questions use the lecture's own terms. They check that the system can find material when the student already knows the right vocabulary.
- **Paraphrased** questions ask about the same ideas in everyday wording, the way a student who doesn't remember the term might ask. They test whether retrieval works on meaning rather than shared keywords.

Example pair, both answered by chunk `L03_p15` (the Markov assumption slide):

| | Question |
|---|---|
| Direct (Q04) | *What is the Markov assumption in n-gram language models?* |
| Paraphrased (Q05) | *Why can a language model look at just a few previous words instead of the whole sentence so far?* |

Four direct/paraphrased pairs share a gold chunk (Q01/Q02, Q04/Q05, Q17/Q18,
Q25/Q26). Some prompts ask about different aspects of the same concept. For
example, Q04 asks what the Markov assumption is, and Q05 asks why a shorter
history can be useful.

## 4. Evaluation Methodology

For each question, the retrieval system returns a ranked list of chunk IDs.
A retrieved chunk counts as **correct** only if its `chunk_id` exactly matches
the question's `correct_chunk_id`. Let `N` be the number of answerable
retrieval questions in the split or subgroup being reported.

- **Top-1 accuracy**: the share of questions where the first result is the correct chunk.
  `Top-1 = (# questions where rank 1 = correct_chunk_id) / N`
  *If the student reads only the first result, how often is it the right slide?*
- **Top-3 accuracy**: the share of questions where the correct chunk is anywhere in the first three results.
  `Top-3 = (# questions where correct_chunk_id is in ranks 1–3) / N`
  *If the student scans a short list, how often is the answer in it?*

The gap between Top-1 and Top-3 is the share of questions whose gold chunk
appears second or third. Judging whether the first-ranked slide is related
requires reviewing that slide separately.
An empty result counts as a miss on an answerable retrieval question.
Documented alternative slides can inform error analysis. A top-three list
containing only an alternative remains a miss under the primary metric.

**Illustrative example** (made-up IDs, not a result):

| Question | correct_chunk_id | Retrieved (ranks 1, 2, 3) | Top-1 | Top-3 |
|---|---|---|---|---|
| Qa | C12 | C12, C40, C07 | hit | hit |
| Qb | C33 | C31, C33, C02 | miss | hit |
| Qc | C08 | C50, C51, C19 | miss | miss |

Here Top-1 = 1/3 and Top-3 = 2/3.

## 5. Evaluation Comparison

Report Top-1 and Top-3 as hit counts and percentages for each retrieval
method and each split. Use the same approved corpus version for every method
in a comparison and record the corpus and question hashes with the results.

| Split | Overall denominator | Direct | Paraphrased | Lecture 3 | Lecture 4 |
|---|---:|---:|---:|---:|---:|
| Development | 30 | 15 | 15 | 15 | 15 |
| Held-out | 20 | 10 | 10 | 10 | 10 |

Each held-out lecture has five questions of each wording type. Report each
split's overall and subgroup results in its own table. Report any gaps by
wording type or lecture within that split. For a Top-1 miss, inspect the
passage at rank 1. For a Top-3 miss, inspect every returned passage in ranks
1–3. Record each inspected rank as a fully supporting alternative, related
(partial support or a different example), or unrelated. Record an empty
ranking as `no results`. Both metrics still score the exact gold chunk ID.
Keep the QA cases outside all Top-1 and Top-3 denominators, including cases
with a corpus answer.

### Running the shared evaluator

Install the root requirements in a virtual environment. All four methods and
their public metadata getters are available on `main`. The pretrained
methods need the pinned GloVe and MiniLM resources described in the
[retrieval setup](retrieval.md). From the repository root, run
`python -m evaluation --help` for CLI usage. For isolated verification, call
`evaluation.runner.run_evaluation(..., project_folder=...)` with a scratch
project containing only synthetic CSVs. `--chunks-path` changes only the
corpus, so it does not override the CLI's question split.

Use the following commands for the official Issue #15 comparisons once the
prerequisites below are met. Choose fresh run IDs for each execution.

```bash
python -m evaluation --methods keyword tfidf word_embeddings sentence_transformer --split development --run-id issue-15-dev
python -m evaluation --methods keyword tfidf word_embeddings sentence_transformer --split heldout --run-id issue-15-heldout
```

| Argument | Behavior |
|---|---|
| `--methods` (alias `--method`) | One or more space-separated method IDs. The default is `tfidf`. The runner checks the installed retrievers through `available_methods()` and reports unavailable selections. |
| `--split` | `development` reads `data/questions.csv` and is the default. `heldout` reads `data/questions_heldout.csv` and is reserved for the approved comparison. |
| `--chunks-path` | Corpus CSV path. The default is `data/chunks.csv` in the repository. |
| `--run-id` | A fresh ID for each invocation, including when switching splits. Start with an ASCII letter or digit and use only ASCII letters, digits, hyphens, and underscores. Omit it to use a UTC timestamp. |

Each selected method reads the same private snapshot of the captured corpus
bytes. The runner hashes those bytes and the question bytes it parses with
SHA-256, and stores the source paths in metadata. The runner publishes the
complete run under `results/<run_id>/<split>/<method>/` and rejects an existing
run ID.

- `predictions.csv` contains question and gold IDs, ranked chunk IDs and
  scores as parallel JSON arrays, and Top-1 and Top-3 hit flags.
- `metrics.json` contains counts and accuracy fractions overall, by wording
  type, and by lecture document. The CLI displays accuracy as percentages.
- `metadata.json` records the run ID, split, input paths, hashes and counts,
  Git commit and dirty status, Python version, and evaluation `top_k`.

After building each retriever, the runner reads its public `get_metadata()`
method. It validates and saves the returned method ID, effective
`retrieval_parameters`, `model_id`, `model_revision`, and installed
`dependency_versions`. Keyword and TF-IDF use null model fields, and
keyword may report an empty dependency dictionary. Pretrained methods must
supply a model identifier and a revision or verified resource checksum.
The runner requires nonempty retrieval parameters for every method. Methods
with external dependencies must report installed library versions. Validation produces
`retriever_configuration_status: complete`. A retriever without the getter
produces `incomplete`, with any known installed dependency versions recorded.
A failing getter or invalid metadata stops the run before publication.
[Public metadata implementation](https://github.com/paria03/CourseLens/pull/34) · [Shared contract](interfaces.md#retriever-configuration-metadata)

Issue #13 compatibility sign-off is complete through merged PR #39. Before the
official Issue #15 runs, merge the reviewed Issue #12 evaluator, verify the
frozen file hashes, and fix the method settings before viewing held-out scores.
Use the same frozen corpus and four methods for both splits and require
complete retriever configuration metadata. Report the two splits separately.
Issue #16 handles QA after its QA and clarification dependencies are ready,
using the fixed-passage workflow in section 7.
[PR #39](https://github.com/paria03/CourseLens/pull/39) · [Issue #15](https://github.com/paria03/CourseLens/issues/15) · [Issue #16](https://github.com/paria03/CourseLens/issues/16)

## 6. Initial TF-IDF Results

Our first baseline represents each of the 91 chunks as a TF-IDF vector, ranks chunks by cosine similarity to the question, and scores the ranking against `correct_chunk_id` as described in section 4. The table below records the historical results on the original corpus and questions, as presented in Project Update 2.

| Question group | Questions | Top-1 | Top-3 |
|---|---|---|---|
| All questions | 30 | 8/30 (26.7%) | 16/30 (53.3%) |
| Direct | 15 | 6/15 (40.0%) | 12/15 (80.0%) |
| Paraphrased | 15 | 2/15 (13.3%) | 4/15 (26.7%) |
| Lecture 3 | 15 | 3/15 (20.0%) | 6/15 (40.0%) |
| Lecture 4 | 15 | 5/15 (33.3%) | 10/15 (66.7%) |

- **Direct questions did much better than paraphrased ones** (Top-3: 80.0% vs 26.7%). This fits what a keyword-weighting method would be expected to do: it finds the slide far more often when the question shares the slide's vocabulary.
- **Lecture 4 questions did better than Lecture 3 questions** in this run. With 15 questions per group, these gaps rest on a handful of questions and should be read as initial observations.
- The gap between direct and paraphrased questions motivated including
  semantic retrieval in the Issue #15 comparison.

The original command, `python evaluate_tfidf.py`, writes to the historical
`results/tfidf_*` paths. Use the shared evaluator's run directories for new
comparisons.

## 7. QA evaluation with fixed passages

Read each row in `data/qa_cases.csv` and resolve `passage_ids` against
`data/chunks.csv` in the listed order. Pass those chunks in the shared
passage shape to `answer_question(question, passages, history=None)`. A
constant `score` of `0.0` can fill the match schema for these fixtures since
there is no retrieval step. Pass the question and supplied chunks alone.
Use the rest of the CSV to grade the result. [Shared QA interface](interfaces.md#grounded-answers)

| Column | Use |
|---|---|
| `case_id`, `question` | Stable case identifier and student prompt |
| `category` | `supported`, `corpus_unsupported`, `insufficient_context`, or `ambiguous` |
| `expected_status` | `answered` or `insufficient_evidence` from the shared QA interface |
| `passage_ids` | Space-separated IDs to supply. A blank field means an empty passage list. |
| `evidence_chunk_ids` | Space-separated IDs of required answer evidence for answered cases or withheld answer evidence for insufficient-context cases. Blank when there is no justified answer to cite. |
| `expected_behavior`, `rationale` | Answer points or refusal behavior and why that outcome is warranted |

| Category | Cases | Expected answered | Expected insufficient evidence |
|---|---:|---:|---:|
| Supported | 3 | 3 | 0 |
| Corpus unsupported | 3 | 0 | 3 |
| Insufficient supplied context | 3 | 0 | 3 |
| Ambiguous | 2 | 1 | 1 |
| Total | 11 | 4 | 7 |

Corpus-unsupported cases ask for information absent from the two lectures.
Insufficient-context cases have an answer in the corpus but leave the
answer-bearing slide out of the supplied passages. The ambiguous pair uses
one prompt twice. The passages resolve its meaning in QA10 and leave two
plausible meanings in QA11. For QA11 an explanatory refusal suffices under
the shared interface. No clarification turn is required.

Review each response against the case's supplied text and expected behavior.

- **Supported answers** pass when the status is `answered`, every required
  answer point is present, and each factual claim follows from the passages.
  Equivalent phrasing and correctly rounded values are acceptable. Record
  the pass count out of the four expected answers.
- **Refusals** pass when the status is `insufficient_evidence`, the message
  explains what the passages cannot establish, and the sources list is empty.
  Record the pass count out of the seven expected refusals and break it down
  by category. Record unsupported answers and refusals on answerable cases.
- **Citations** pass when every required evidence ID is cited and each
  citation matches the `chunk_id`, `document` and integer `page` of a
  supplied passage that supports a claim in the answer. Check each claim
  against its citations. A citation to a supplied but irrelevant slide
  fails. Report the pass count out of the four expected answers, including
  missing answers as failures. Refusal sources are checked in the refusal
  score.
- **Errors** satisfy neither expected status. Record provider or runtime
  errors separately from evidence judgments and retain them in the relevant
  expected-outcome denominator.

## 8. Approved evaluation datasets and leakage prevention

| Frozen file | Data rows | SHA-256 of file bytes |
|---|---:|---|
| `data/chunks.csv` | 91 | `c7d80bd7864e190c85c0261ac03bd38f32c47fbfe9b03f8c1101f15027e19b69` |
| `data/questions.csv` | 30 | `6e7c2d370c8bb88ca2008d869b453ea278ba855139814b2bf742cde0ac619a63` |
| `data/questions_heldout.csv` | 20 | `57b4338c311918823ea44927d6614a797de9d5b922b8ba266fa6048457838451` |
| `data/qa_cases.csv` | 11 | `baa8c866c78502c3be2705976acded31dfa781892315dec8d96b5b488536683d` |

Recompute the dataset hashes from the repository root with
`shasum -a 256 data/chunks.csv data/questions.csv data/questions_heldout.csv data/qa_cases.csv`.
Row counts exclude the header. The [reproducibility notes](data_review.md#historical-baseline-and-audit-check)
document the original TF-IDF run and the corpus audit's development checks.

Paria approved the held-out and QA datasets in PR #28. Issue #27 rechecked the
primary and alternative evidence for retrieval and the supplied and withheld
evidence for QA. All three question and case CSVs kept their approved bytes.
Coordinate any further corrections, update the dataset version and hashes, and
rerun affected methods before publishing comparisons.
[Dataset approval and merge](https://github.com/paria03/CourseLens/pull/28) · [Evidence recheck](data_review.md#evaluation-evidence-and-freeze)

Use development questions or separate development fixtures for tuning retrieval
parameters, model choices, prompts, or refusal behavior. Index only lecture
passage text. Keep held-out questions, labels, and these QA cases out of
tuning inputs and examples. Set retrieval parameters and QA prompts before
the final run. Question authoring and evidence review use passage content
with no rankings or model outputs.

No accidental exposure was observed during Issue #5. The candidate questions
were accessed for authoring and static checks. No retrieval or QA evaluation
was run on either candidate file. If a candidate is accidentally exposed
in tuning or premature testing, log its ID, date, component, and use. Review
whether to exclude or replace the affected items before claiming a clean
held-out result. Update the counts and hashes for any approved replacement
and disclose the exposure with the reported results.

## 9. Limitations

- **Small dataset.** Each development question is worth about 3.3 percentage
  points overall. Each held-out question is worth 5 points overall and 10
  points in a ten-question group. A few questions can move the percentages.
- **Exact chunk-ID scoring and overlapping concepts.** Some ideas appear on more than one slide, such as Laplace smoothing and Bayes' Rule in both lectures, and the summary slides that restate earlier definitions. Because each question has a single correct chunk, retrieving a related slide counts as a miss even when it is relevant. We will flag these cases in the error analysis rather than count them as correct.
- **Text representation.** The historical extraction lost image formulas,
  table structure, and column associations. The audit restored verified
  information, including the L1/L2 comparison. The resulting passages still
  condense some visual material, and the [corpus audit](data_review.md#source-caveats)
  documents source discrepancies that limit which claims can be made.
