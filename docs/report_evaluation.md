# CourseLens evaluation

## Dataset and preparation

CourseLens searches two NLP lectures, Language Models and Statistical Task
Classification. Of 97 PDF pages, six cover or orientation pages were excluded.
The frozen corpus (`issue-27-v1`) has one passage per instructional slide, with
52 from Lecture 3 and 39 from Lecture 4. An initial audit corrected 62 passages
and clarified three development prompts. A follow-up enriched 36 passages
with verified formulas, table entries and visual descriptions while preserving
slide IDs and gold labels. Retrieval indexes the passage text, including
plain-English descriptions and inline LaTeX. Slide title, section and topic
metadata support display and clarification.
[Corpus audit](data_review.md) · [Dataset manifest](data_manifest.json)

| Split | Questions | Direct | Paraphrased | Lecture 3 | Lecture 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 30 | 15 | 15 | 15 | 15 |
| Held-out | 20 | 10 | 10 | 10 | 10 |

Direct prompts use lecture terms. Paraphrased prompts describe the material
in everyday language. Each question has one primary gold slide. Some share
the same gold slide, and the question review records supporting alternatives.
Each held-out lecture contributes five questions of each wording type.
[Question review](question_review.md) · [Evaluation plan](evaluation_plan.md)

## Evaluation methodology

All four methods indexed the same frozen passages and received the same
questions within each split. The shared evaluator recorded up to three ranked
chunk IDs for each query. Top-1 counts a hit when the first ID matches the
primary gold ID. Top-3 counts a hit when any of the first three IDs matches.
Accuracy divides the hit count by all questions in the split or subgroup.
An empty list receives zero credit. The evaluator groups each question by its
wording and by the lecture containing its gold slide. The 11 fixed-passage
QA cases are outside the retrieval denominators.

The official runs are `issue-15-dev` and `issue-15-heldout`. Settings were
fixed before both runs. The run manifest records the frozen input hashes,
code revision, model pins and saved output hashes.
[Run manifest](../results/issue-15-manifest.json) · [Saved rankings and settings](../results/issue-15-comparison.md#reproducing-the-runs)

## Retrieval methods

| Method | How it ranks slides |
| --- | --- |
| Keyword | Counts distinct shared lowercase word tokens. |
| TF-IDF | Compares lowercase unigram vectors by cosine similarity, with smoothed inverse document frequency and L2 normalization. |
| GloVe | Averages 50-dimensional GloVe Wiki/Gigaword vectors over in-vocabulary token occurrences, then normalizes and compares by cosine similarity. Common words remain in the average. |
| MiniLM | Encodes the query and each slide with the pinned `all-MiniLM-L6-v2` sentence transformer and compares normalized embeddings by cosine similarity. The encoder sees at most 256 model tokens per input. |

All methods return positive scores and resolve exact ties by chunk ID.
[Retrieval settings](retrieval.md) · [Official run metadata](../results/issue-15-comparison.md#reproducing-the-runs)

## Results and interpretation

<!-- Overall table populated from the generated comparison CSVs. -->
| Method | Development Top-1 | Development Top-3 | Held-out Top-1 | Held-out Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 10/30 (33.3%) | 16/30 (53.3%) | 6/20 (30.0%) | 8/20 (40.0%) |
| TF-IDF | 11/30 (36.7%) | 17/30 (56.7%) | 7/20 (35.0%) | 11/20 (55.0%) |
| GloVe | 6/30 (20.0%) | 11/30 (36.7%) | 2/20 (10.0%) | 3/20 (15.0%) |
| MiniLM | 15/30 (50.0%) | 20/30 (66.7%) | 8/20 (40.0%) | 10/20 (50.0%) |

MiniLM led development on both cutoffs. Its clearest Top-1 advantage was on
Lecture 4 (10/15, compared with TF-IDF's 6/15), while the two tied at 5/15
on Lecture 3. MiniLM also led both wording groups on development at both cutoffs.

On held-out questions, MiniLM led Top-1 and got 7/10 direct questions first,
compared with 4/10 for TF-IDF. TF-IDF led paraphrases at both cutoffs (3/10
and 4/10, compared with MiniLM's 1/10 and 2/10). At Top-3, TF-IDF led MiniLM
by one hit on Lecture 3 (5/10 vs. 4/10) and tied it on Lecture 4 (6/10).
GloVe had the lowest overall accuracy in both splits. On paraphrased Top-3,
it beat TF-IDF in development (6/15 vs. 5/15) and MiniLM on held-out
(3/10 vs. 2/10).

**Presentation figures** · [Overall](../results/figures/retrieval_overall.png) ·
[Question wording](../results/figures/retrieval_wording.png) ·
[Lecture](../results/figures/retrieval_lecture.png)

**Complete tables** · [Development CSV](../results/figures/development_comparison.csv) ·
[Held-out CSV](../results/figures/heldout_comparison.csv)

## Retrieval error analysis

The cases below come from the frozen questions, corpus and saved predictions.
Ranks refer to the official Top-3 lists.
[Development questions](../data/questions.csv) · [Held-out questions](../data/questions_heldout.csv) ·
[Indexed passages](../data/chunks.csv) · [Saved predictions by method](../results/issue-15-comparison.md#reproducing-the-runs)

- **Where MiniLM gained on development.** Against TF-IDF, MiniLM had six
  Top-1 hits unique to it and TF-IDF had two unique hits. MiniLM picked
  Lecture 4 p. 15 first on Q21, connecting “a good signal” and “common filler
  words” to a slide about distinctive terms and the limits of generic
  stopwords. TF-IDF returned Naive Bayes, next-word prediction, and the
  TF-IDF definition (L04 p. 8, L03 p. 4, L04 p. 16). On Q24, MiniLM found
  the “solid”/“not solid” comparison first (L04 p. 26), with related
  Naive Bayes slides at ranks 2 and 3 (pp. 25, 12). TF-IDF returned raw
  counts, the independence assumption and probability calibration
  (L04 pp. 36, 8, 12), which lack the negation example. These cases
  suggest contextual matching helped link the prompt to the teaching example.
- **Where TF-IDF gained on held-out.** At Top-3, TF-IDF picked up two
  paraphrases MiniLM missed, H07 and H09. MiniLM alone picked up the direct
  trigram denominator question H02. Those three cases account for the
  one-hit overall gap between the two methods. On H07, TF-IDF and GloVe put
  L03 p. 22 first. It says to stop at `</s>`. The exact shared words with
  the prompt are “a,” “is,” “time” and “to,” and “time” repeats in the
  slide's generated news example. The overlap offers a possible lexical
  cue. MiniLM's language model definition, summary and perplexity intuition
  (L03 pp. 5, 55, 30) omit the stopping rule.
  On H09, TF-IDF found the slide warning against assuming low perplexity
  transfers to other tasks at rank 2 (L03 p. 30). Rank 1 was a separate
  text classification warning (L04 p. 25). MiniLM returned the model
  definition, lecture summary and unseen-event example (L03 pp. 5, 55, 28).
  The gold passage shares “scores” and “tasks” with the prompt, a plausible
  lexical cue. At Top-1, TF-IDF's extra paraphrased hits were H07 and H17.
  On H17, the words “positive,” “three” and “reviews” are all on the
  class-prior slide (L04 p. 11), which gives 1/3. MiniLM placed it second
  behind a confusion matrix for a different set of reviews (L04 p. 39).
- **GloVe misses.** GloVe returned three results for every held-out question,
  yet scored 0/10 on direct Top-3. Checking the vocabulary of the exact
  pinned GloVe resource showed that only H01 (`unigram`) and H05 (`bigram`)
  lost any query tokens among those ten direct prompts. H15 retained all
  tokens, including “convergence,” “gradient,” and “pseudocode,” but
  returned a language-model summary, definition and classifier comparison
  (L03 pp. 55, 5 and L04 p. 27). Keyword, TF-IDF and MiniLM all found the
  exact pseudocode slide first (L04 p. 33). On H14, GloVe returned the
  related BCE formula first (L04 p. 30), followed by add-k parameter selection
  and document classification (L03 p. 39 and L04 p. 7). Averaging static
  vectors with common words still included may dilute technical cues and
  word relationships. This remains a hypothesis about the saved rankings.
- **Near misses and alternatives.** On H14, MiniLM ranked the annotated
  gold example L04 p. 31 second and TF-IDF ranked it third. Both put p. 30
  first. Its equation also supports the answer because substituting label 0
  leaves the `log(1 - p)` term inside the negative mean. The p. 31 PDF's worked
  example appears to swap the two log-column headings, so the indexed
  passage highlights the annotated equation. On H18, all four missed the
  primary L04 p. 17. Keyword, TF-IDF and MiniLM still returned L04 p. 20
  at ranks 1, 3 and 2, respectively. The audited passage retains the
  “gardens” row (0.143 and 0.200). Page 17 explains the difference by
  dividing one occurrence by seven versus five tokens. Keyword also returned L04 p. 16,
  which contains the formula and both example documents. The one-slide
  boundary separates the calculation from a later comparison table.
- **Missing evidence in the retrieved set.** On H19, the correct slide
  L04 p. 29 explicitly assigns class 1 at 0.5, and all four methods missed
  it. MiniLM's three slides cover the confusion matrix, accuracy and
  precision/recall (L04 pp. 39, 38, 40). They give classification context
  without the decision threshold. This is a retrieval miss on an
  answerable question. [Fixed-passage refusal results](#fixed-passage-qa)
- **Formula extraction and MiniLM's input window.** Tokenizing the frozen
  passage text with the pinned tokenizer confirmed that 9/91 passages
  exceed 256 tokens (maximum 415). H02's gold L03 p. 17 loses the end of
  its LaTeX trigram fraction, including the denominator, but the earlier
  transcription and description keep that evidence in the window. MiniLM
  ranked it first. H05's gold L03 p. 52 likewise keeps its zero-floor and
  continuation-probability explanations in the window while losing the
  trailing LaTeX for the interpolation weight and continuation probability.
  MiniLM and keyword returned it first. TF-IDF ranked it third behind L03
  p. 49, which mentions the zero floor in a cross-reference, and p. 3,
  a speech recognition example. Every method missed H12 despite its
  Boolean TF rule appearing early on gold L04 p. 22. MiniLM returned the
  basic TF-IDF, normalized TF and IDF slides (L04 pp. 16–18). These cases
  show what text is omitted and retained. They leave the effect of
  truncation on ranking unresolved.
  [Source audit and formula caveats](data_review.md#issue-27-follow-up-audit--december-4-2026-pacific-time) ·
  [MiniLM window](retrieval.md#minilm-input-window-decision)

## Retrieval limitations

The benchmark covers two lectures in one course. One question shifts
held-out accuracy by five percentage points overall or ten within a subgroup.
Shared topics and gold slides also limit the independence of cases. These
scores describe the fixed splits. Exact-ID scoring can miss useful evidence
on neighboring slides, and a Top-3 hit leaves open whether rank 1 was useful.
Text transcriptions retain selected formula and visual details, while their
layout and some source details are lost. MiniLM's input window further limits
what it can use for ranking. The observed lexical and contextual patterns
suggest possible explanations for individual rankings.

## Historical baseline comparison

| Development TF-IDF run | Top-1 | Top-3 | Direct Top-3 | Paraphrased Top-3 |
| --- | ---: | ---: | ---: | ---: |
| Project Update 2 | 8/30 | 16/30 | 12/15 | 4/15 |
| Issue #15 on `issue-27-v1` | 11/30 | 17/30 | 12/15 | 5/15 |

The original baseline predates the corpus audits and three development
wording changes. The historical comparison shows how the TF-IDF results
changed across project versions, with both passage and question changes
between the runs. [Historical metrics](../results/tfidf_metrics.json) ·
[Audit reproducibility notes](data_review.md#historical-baseline-and-audit-check)

## QA evaluation

All 11 cases (QA01–QA11) were exposed during prompt tuning on December 6,
2026 (Pacific time). The two v1 runs informed the v2 revision, which was
tested on the same cases. **Zero held-out QA cases were evaluated.** The
retrospective review provides development evidence on these cases.
[QA evaluation plan](evaluation_plan.md#7-qa-evaluation-with-fixed-passages) ·
[Issue #16 review and exposure log](evaluation.md)

### Fixed-passage QA

Three recorded Claude Haiku 5.5 runs used predetermined passages and bypassed
retrieval, evidence floors and conversation history. The reviewer checked
answer support, refusals and claim-level citations. Support and citation
passes use the four expected answers as the denominator. Refusal accuracy
uses the seven expected refusals for unsupported, insufficient-context and
unresolved ambiguous questions. Unsupported claims are counted across
answered responses. Runtime errors remain in the expected-outcome
denominators.

<!-- Fixed-passage table derived from the saved Issue #16 review summaries. -->
| Measure | [v1 · thinking disabled · 500 tokens](../results/qa_review/real_provider/fixed-20261207T064857Z-summary.json) | [v1 · default thinking · 1500 tokens](../results/qa_review/real_provider/fixed-20261207T070026Z-summary.json) | [v2 · thinking disabled · 1500 tokens](../results/qa_review/real_provider/fixed-20261207T071725Z-summary.json) |
| --- | ---: | ---: | ---: |
| Status matches | 10/11 | 8/11 | 11/11 |
| Supported answers | 4/4 | 3/4 | 4/4 |
| Appropriate refusals | 6/7 | 5/7 | 7/7 |
| Citation passes | 4/4 | 3/4 | 4/4 |
| Answered responses with unsupported claims | 1/5 | 1/5 | 0/4 |
| Provider/runtime errors | 0/11 | 1/11 | 0/11 |

QA06 used the application's empty-input refusal in each run, so the v2
record combines provider replies and one local refusal. The v1 default-thinking
run timed out on QA01. Both v1 runs inferred the add-k value from a Laplace
add-one example (QA07). The withheld exercise gives k = 0.1, and v2 declined
to infer it. In QA02, all three runs used the restored recall formula and
confusion matrix to compute 7/(7 + 13) = 35%, citing Lecture 4 pp. 39–40.
The runs varied in thinking settings and token budgets, so the results
cannot isolate the prompt revision's effect. The archived inputs reconstruct
passages from the frozen corpus using recorded IDs. The logs omit the
literal provider payloads.

### Recorded conversation

One selected TF-IDF Top-3 demo used the v2 provider configuration. An offline
replay reconstructed the QA inputs and evidence-floor exclusions. The app
clarified a broad question, answered after topic selection, routed a bounded
follow-up and cleared the Naive Bayes anchor on a switch to language-model
smoothing. The saved trace contains the provider replies and app-derived
source labels.

<!-- Conversation metrics derived from the saved Issue #16 trace. -->
Routing passed on 4/4 turns, and QA answered 3/3 attempted answer turns.
Factual support passed for 1/3 answers and claim-level citation support
passed for 1/3. Unsupported claims appeared in 2/3 answers. Source
metadata matched on 6/6 answer citations.

After the successful topic reset, the answer cited `L03_p55` for the purpose
of smoothing but added that unseen sequences would otherwise get zero
probability. Neither eligible passage (`L03_p44`, `L03_p55`) supported that
claim without qualification. The illustrative `L03_p31` fell below the
TF-IDF evidence floor. Matching source metadata and correct routing can
coexist with a grounding failure. The single selected trace leaves behavior
across other conversations and configurations unevaluated.
[Reviewed conversation trace](../results/qa_review/real_provider/guidance-20261208T084150Z.json)

### Mocked interaction checks

<!-- Mocked metrics derived from the saved Issue #16 routing record. -->
The input-capture stub checked the same follow-up after the switch and in a
fresh session. Both probes (2/2) excluded the previous Naive Bayes anchor
and its passages. The post-switch probe used the new smoothing anchor and
the fresh-session probe sent the bare question. The stub generated no model
replies.
[Mocked routing record](../results/qa_review/mocked/guidance-routing.json)

### Teammate adjudication and release disposition

- **QA11, v1 default thinking.** The final review accepted “a message flagged
  as spam” as a description of the predicted-positive label. The answer
  still failed the refusal criterion because the question left the intended
  task unresolved.
- **Conversation follow-up.** Routing passed. The final review found “can
  break the classifier” unsupported by the cited passages. They establish
  the zero-probability problem and the add-one adjustment. The broader
  consequence failed factual and claim-level citation support.

Both judgments are final. The review also confirmed the grounding failure
after the topic switch. Its release disposition remains open under Issue #23.
[PR #46 teammate review](https://github.com/paria03/CourseLens/pull/46#pullrequestreview-6237409416) ·
[Release checks #23](https://github.com/paria03/CourseLens/issues/23) ·
[Teammate review cases](qa_teammate_review.md)

## Reproduce the figures and tables

Install the pinned plotting dependency with
`python -m pip install -r requirements-evaluation.txt`. From the repository
root, export figures and tables from the saved metrics.

```bash
python evaluation/plot_results.py \
  --development-run results/issue-15-dev \
  --held-out-run results/issue-15-heldout \
  --output-dir results/figures
```

The three 16:9 PNGs compare the splits side by side, and each split's CSV
contains exact hit counts, denominators and percentages. Either run flag
also works on its own. For the shared install, the root
`-r requirements-evaluation.txt` include
belongs to Paria's release integration under [Issue #19](https://github.com/paria03/CourseLens/issues/19).
[Presentation handoff](evaluation_handoff.md)
