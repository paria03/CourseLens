# CourseLens evaluation handoff for Angelina

## Retrieval slides

- Use the 16:9 overall figure for the main results slide and the two
  breakdowns for the discussion of errors. [Overall](../results/figures/retrieval_overall.png) ·
  [Question wording](../results/figures/retrieval_wording.png) ·
  [Lecture](../results/figures/retrieval_lecture.png)
- On development (`issue-15-dev`), MiniLM led with 15/30 at Top-1 (50%) and
  20/30 at Top-3 (66.7%). On held-out (`issue-15-heldout`), MiniLM led Top-1
  with 8/20 (40%) and TF-IDF led Top-3 with 11/20 (55%). MiniLM led the held-out
  direct questions and TF-IDF led the paraphrases.
- Top-1 and Top-3 measure whether the primary gold slide appears at rank 1 or
  within ranks 1–3. The benchmark covers two lectures. One held-out hit
  shifts the overall score by five percentage points, and exact-ID scoring
  can miss usable evidence on neighboring slides. H18 illustrates that
  limitation. [Development CSV](../results/figures/development_comparison.csv) ·
  [Held-out CSV](../results/figures/heldout_comparison.csv) ·
  [Run manifest](../results/issue-15-manifest.json) ·
  [Retrieval error analysis](report_evaluation.md#retrieval-error-analysis)

## QA and demo

- Fixed passages, Claude Haiku 5.5 v2 (`fixed-20261207T071725Z`). Supported
  answers 4/4, appropriate refusals 7/7, citation passes 4/4 and answers
  with unsupported claims 0/4. All 11 cases were exposed during prompt
  tuning and zero held-out QA cases were evaluated. One refusal came from
  the application's empty-input guard.
- Recorded TF-IDF Top-3 conversation (`guidance-20261208T084150Z`). Routing
  passed 4/4. Factual support passed 1/3, claim-level citation support
  passed 1/3, and 2/3 answers contained unsupported claims.
  The follow-up overstated the zero-probability consequence for Naive Bayes.
  After a successful topic reset, the next answer made an unqualified
  zero-probability claim beyond the eligible slides.
- The mocked post-switch and fresh-session input probes passed 2/2 and
  generated no model replies.
- For the demo, use H20 for a retrieval success across all four methods, H07
  for a retriever comparison, QA02 for the restored recall formula (35%),
  and QA04 for a refusal. Use the recorded TF-IDF sequence for clarification,
  follow-up and the topic switch. The QA evidence covers a small exposed set
  and one selected conversation. [Demo cases and expected sources](demo_cases.md)

## Final review and release disposition

The completed review accepted the v1 default-thinking QA11 predicted-positive
interpretation and retained the refusal failure. That run had 1/5 answers
with unsupported claims. The Naive Bayes follow-up claim “can break the
classifier” was judged unsupported. The topic-switch failure remains open
for release disposition under Issue #23.
[Final QA judgments](report_evaluation.md#teammate-adjudication-and-release-disposition) ·
[Release checks #23](https://github.com/paria03/CourseLens/issues/23)
