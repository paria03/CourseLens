# CourseLens evaluation

## Dataset preparation and corpus audit

CourseLens retrieves slide-sized passages from two NLP lectures. The initial
audit compared the extracted passages with all 97 PDF pages, including the
rendered equations, charts, tables, and examples. The corpus keeps one passage
per instructional slide. Six cover or orientation slides were excluded.
Lecture 3 (Language Models) contributes 52 passages and Lecture 4 (Statistical
Task Classification) contributes 39. The audit corrected 62 passages and
clarified three development questions while retaining the slide identities,
source references, and gold labels. [Corpus audit](data_review.md)

The reviewed corpus for final comparisons is `issue-27-v1`. The merged manifest
records its file hashes and retains the audit's earlier candidate wording.
The Issue #1 announcement confirms the reviewed freeze after PR #36 merged.
[Data manifest](data_manifest.json) · [Freeze announcement](https://github.com/paria03/CourseLens/issues/1#issuecomment-7447771843)

## Formula and visual content restoration

The follow-up audit enriched 36 of the 91 passages using the original slides.
It added verified inline LaTeX and short English explanations for formulas
such as perplexity, add-k smoothing, TF-IDF, and binary cross-entropy. The
searchable text also preserves selected visual relationships, such as the L1
diamond and L2 circle in Lecture 4's regularization slide. The audit recorded
source caveats and omitted details it could not verify, including unreliable
chart values. [Follow-up audit and source caveats](data_review.md)

All 91 passages received slide-title, section, and topic fields. `slide_title`
records the title on the source slide, `section` identifies its broad lecture
section, and `topic` is a reviewed label for clarification. Retrieval indexes
the passage `text` field, including the restored descriptions and equations.
[Metadata and indexed field](data_manifest.json)

## Development and held-out question design

Direct questions use lecture terminology. Paraphrased questions use everyday
wording for lecture concepts. Each answerable question has one primary gold
chunk ID assigned from slide evidence. Some concepts share a gold slide across
multiple questions. The question review also records other potentially relevant
slides for qualitative review. Issue #27 rechecked the labels and fixed QA
evidence against the enriched corpus and retained the existing question files.
[Question review](question_review.md) · [Corpus follow-up](data_review.md)

| Split | Questions | Direct | Paraphrased | Lecture 3 | Lecture 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 30 | 15 | 15 | 15 | 15 |
| Held-out | 20 | 10 | 10 | 10 | 10 |

Each held-out lecture has five direct and five paraphrased questions. Use
development data for tuning and reserve held-out questions for the approved
comparison. Disclose any held-out exposure used to inform later changes.
The independent QA cases are outside both retrieval denominators.
[Evaluation plan](evaluation_plan.md) · [Approved question and QA datasets](https://github.com/paria03/CourseLens/pull/28)

## Retrieval evaluation methodology

The planned comparison covers keyword matching, TF-IDF, static word embeddings,
and sentence-transformer retrieval. Each method receives the same frozen passage
text and the same questions within a split. The runner builds each index once
on a snapshot of the corpus and retrieves up to three ranked chunks per question.
Labels and question text are excluded from the index. Each split has a distinct
run ID. The runner saves per-question rankings and hit flags, overall and
subgroup metrics, input hashes, code revision, and retriever configuration
metadata when available. Use those records to identify the official runs on
`issue-27-v1`. [Shared runner PR](https://github.com/paria03/CourseLens/pull/31) · [Final comparison protocol](https://github.com/paria03/CourseLens/issues/15)

### Top-1 and Top-3

| Metric | Hit condition | Accuracy |
| --- | --- | --- |
| Top-1 | The first returned chunk ID equals the primary gold ID. | Top-1 hits divided by all questions in the split or subgroup. |
| Top-3 | A returned chunk at rank 1, 2, or 3 equals the primary gold ID. | Top-3 hits divided by all questions in the split or subgroup. |

An empty ranking counts as a miss for both metrics. The difference between
Top-3 and Top-1 is the share of questions with the gold slide at rank 2 or 3.
An alternative slide can provide relevant evidence while still counting as
an exact-ID miss. Report hits and denominators alongside percentages overall,
by wording, and by lecture for each split. [Evaluation plan](evaluation_plan.md)

### Historical Project Update 2 baseline

The original TF-IDF run on the original corpus and development prompts found
the gold slide first for 8 of 30 questions and in the top three for 16 of 30.
Top-3 retrieval found the gold slide for 12 of 15 direct questions and 4 of 15
paraphrased questions. These are historical development results from before
the audits. The relative performance of TF-IDF and semantic methods on the
reviewed corpus remains an empirical question. [Saved Update 2 metrics](../results/tfidf_metrics.json) · [Audit reproducibility notes](data_review.md#historical-baseline-and-audit-check)

### Plotting saved comparisons

The plotter uses Matplotlib for PNG export. From the repository root, install
the pinned plotting dependency with `python -m pip install -r requirements-evaluation.txt`.
Once Issue #15 publishes the approved runs, pass the run directories to the
plotter from the repository root.

```bash
python evaluation/plot_results.py \
  --development-run results/DEVELOPMENT_RUN_ID \
  --held-out-run results/HELDOUT_RUN_ID \
  --output-dir results/figures
```

Either run flag can be used on its own. For each supplied split the script
reads `results/<run_id>/<split>/<method>/metrics.json` and writes three PNGs
and a comparison CSV. Unavailable methods have blank numeric cells and a
`no saved metrics` status in the CSV. Figures list those methods without
plotting bars for them. PR #31 stops a run if a requested method is unavailable
or fails, so a comparison of the remaining methods needs a successfully saved
run for that subset. Use the run metadata to confirm data versions and method
settings before reporting the comparisons.

## QA evaluation methodology

Issue #16 evaluates factual support independently of retrieval. Resolve the
listed passage IDs for each fixed case in the frozen corpus and pass those
passages in order to the QA interface, with no conversation history for the
fixed-passage check. The set contains three supported cases, three
corpus-unsupported cases, three cases with insufficient supplied context, and
two ambiguous cases. Four cases expect an answer and seven expect a refusal.
[Evaluation plan and grading criteria](evaluation_plan.md#7-qa-evaluation-with-fixed-passages)

- **Answer support.** Count a pass when the system answers, covers the required
  points, and each factual claim follows from the supplied passages. Report
  passes out of four expected answers.
- **Refusal.** Count a pass when the system reports insufficient evidence,
  explains the limitation, and returns no sources. Report passes out of seven
  expected refusals, with counts by category.
- **Citations.** On expected answer cases, verify that the required evidence is
  cited and each citation matches the chunk ID, document, and page of a
  supplied passage. Check that the retrieved passages cited for each factual
  claim support that claim. Missing citations and citations to irrelevant
  slides fail this check. Report passes out of four, with missing answers
  counted as failures.
- **Unsupported claims and runtime errors.** Record both explicitly. Keep
  provider errors in the relevant expected-outcome denominator and have a
  teammate review disputed evidence judgments.

Record the case ID, passages, retriever when used, provider/model, prompt
version, response status, and observed evidence. Keep real-provider and mocked
checks distinct. The independent review also checks clarification after a broad
query, a bounded follow-up, a topic switch, and at least one supported question
using restored formula or visual content. Check sources after the clarification
selection and check for stale context after the topic switch. Report these
interaction checks separately from the 11 fixed-passage cases. [Independent QA review protocol](https://github.com/paria03/CourseLens/issues/16)

## Known dataset and evaluation limitations

- The corpus covers two lectures from one course. Subgroups contain 10 or 15
  questions, so one question can move an accuracy by 10 or about 7 percentage
  points. Related topics and shared gold slides limit the independence of cases.
- Exact-ID scoring can miss a useful alternative slide or evidence spread
  across slides. The qualitative review can document this limitation while
  preserving the original hit flags.
- Search uses a reviewed text representation. A formula or visual can lose
  layout, fine detail, or context during transcription. Source caveats also
  limit what a passage can substantiate, even when the correct page is found.
- Restorations change the indexed text and can change tokenization or model
  representations. Differences from Update 2 cannot isolate the effects of
  method choice because the corpus and some development wording also changed.
- The held-out set is reserved for evaluation and remains within the same two
  lectures. The small, fixed QA suite summarizes observed behavior on these
  cases, with judgments tied to the supplied evidence and run configuration.

## Final retrieval results and comparisons — Pending Issue #15

Add the official run IDs, comparison tables, and figures for both splits.
Describe method differences overall, by wording, and by lecture, with the
observed counts and any unavailable methods. [Issue #15](https://github.com/paria03/CourseLens/issues/15)

## Error analysis — Pending Issues #15 and #16

After the official runs, select representative direct and paraphrased cases
across methods, lectures, and observed outcomes. Include successful retrievals,
Top-1 misses where the gold appears within the top three, Top-3 misses, and
empty rankings when present. Use the same questions across methods where
possible. Record QA cases from the independent review as a separate set.

| Review item | What to record |
| --- | --- |
| Successful retrieval | Gold rank and the passage detail that answers the question. |
| Paraphrased failure | How the prompt expresses the concept, what the returned slides cover, and whether vocabulary or concept ambiguity is a plausible factor. |
| Near miss | Gold at rank 2 or 3, plus whether rank 1 is fully supporting, partially related, or unrelated. |
| Alternative relevant slide | Which returned slide could answer the question, and what it supports. Keep the exact-ID score as saved. |
| Extraction limitation | Compare the original slide with the indexed text and record the specific missing, ambiguous, or flattened evidence. |
| Unsupported answer | Identify the unsupported claim, the evidence supplied or withheld, the expected behavior, and any citation error. |

For each reviewed case, record the split, run ID, method, question or QA case
ID, gold or expected evidence IDs, and ranked IDs or supplied passages.
For a Top-1 miss, inspect rank 1. For a Top-3 miss, inspect every returned
passage. Note fully supporting alternatives, partial support, unrelated
passages, and empty rankings. Cite document and page for the supporting
evidence. Label proposed causes as hypotheses and describe the basis for
choosing examples. [Retrieval issue](https://github.com/paria03/CourseLens/issues/15) · [QA issue](https://github.com/paria03/CourseLens/issues/16)

## QA support, refusal, and citation results — Pending Issue #16

Add case counts and denominators, unsupported-claim and citation findings,
provider errors, and the outcomes of the interaction checks. [Issue #16](https://github.com/paria03/CourseLens/issues/16)

## Final conclusions — Pending Issues #15 and #16

Summarize the measured trade-offs, the limits of the comparison, and the QA
evidence after both official reviews are available.
