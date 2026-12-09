---
title: "CourseLens: Finding Answers in Lecture Slides"
subtitle: "CS 467 Natural Language Processing — Final Report"
author: "Team KAP: Krishna, Angelina, Paria"
date: "December 8, 2026"
---

> Code and saved runs: github.com/paria03/CourseLens.

# 1. Team

| Member | Role |
|---|---|
| Angelina | Interface and grounded answers: the Streamlit app, connecting retrieval to an LLM, displaying source references, and handling questions the lectures don't support. Also prepared the first batch of lecture chunks. |
| Paria | Retrieval methods: kept the TF-IDF baseline and added keyword matching, word embeddings and sentence-transformer retrieval behind one shared output format for evaluation and the app. |
| Krishna | Data and evaluation: reviewed the chunks and question labels, prepared additional test questions, compared all methods with Top-1 and Top-3, and analysed results and errors. |

**Shared work.** Together we chose the course module and agreed on the
dataset fields. Paria and Krishna built the question set and the feature
explanation while Angelina finished the data. As a team we reviewed the
labels and verified source references. The final presentation slides, script
and full-team rehearsal were still pending when this report was written.

# 2. Problem and scope

Students often know what they want to ask but not where the lecture covers it,
and they rarely phrase the question with the slide's wording. A student may
ask "why do we use smoothing?" while the slide talks about unseen events and
zero probabilities. Plain keyword search misses that kind of match.

CourseLens is a study assistant for course materials. A student types a
natural-language question; the system returns the lecture slides most likely
to answer it, with document and page. It can also answer by displaying the
full corpus passages selected as evidence for the question, with any
arithmetic computed locally. The design works for any set of lecture slides;
for this project we limited it to two modules of one course.

**Scope.** Two CS 467 lecture PDFs: *03 – Language Models* (55 pages) and
*04 – Statistical Task Classification* (42 pages). The project's core
question is **which retrieval method finds the right slide most often**, so we
compare four methods on the same frozen data, rather than building one large
chatbot.

| Feature | Status |
|---|---|
| Slide retrieval with source document and page (4 methods) | Implemented |
| Streamlit app with method selector and top-k | Implemented (`app.py`, `docs/app.md`) |
| Grounded answers from verified slide passages | Implemented (`qa/`, `docs/report_app.md`; #48, PR #49) |
| Per-method evidence floors (refuse when retrieval is weak) | Implemented (`qa/evidence_floors.json`) |
| Broad-query clarification and up to 3 follow-ups (#18) | Implemented (`qa/query_guidance.py`, `docs/app.md`); rule-based, no extra model calls |
| Multimodal retrieval over slide images | Deferred (future work) |

# 3. Background and related work

Several published systems connect student questions with course materials.
CourseLens borrows their retrieve-then-answer pattern but concentrates on
measuring retrieval itself.

- **CourseAssist** (Feng, Liu and Ghosal, 2024) is an LLM tutor for computer
  science courses. It combines retrieval-augmented generation with
  user-intent classification and question decomposition so responses stay
  aligned with a specific course and its learning goals. It was evaluated on
  50 question–answer pairs from a programming-languages course.
- **RetLLM-E** (Mitra et al., AAAI 2024) answers questions on course forums
  such as Piazza and EdSTEM. It retrieves both previously answered
  instructor Q&A and segments of course documents, then prompts an LLM with
  that context.
- **From Slides to Chatbots** (Dinh, Schumacher and Niehues, NSLP @ LREC 2026)
  compares retrieval-augmented generation with continued pre-training on
  university slides and transcripts. With course-sized material, RAG was the
  more effective and efficient option, and giving the generator slides as
  images beat text-only retrieval.

The last finding is directly relevant to our limitation that slides are
turned into text (Section 8).

**Local background.** The MAGICS Lab AI Tutor was discussed in our first
presentation. This description comes from the team's own account and has not
been independently verified for this report.

# 4. Data

## 4.1 Corpus

Each included slide is one passage ("chunk") that keeps its source reference.
Six cover and orientation-map pages are excluded (L03 pp. 1, 2, 26; L04 pp. 1,
2, 24), leaving **91 chunks: 52 from Lecture 3 and 39 from Lecture 4.**

| Field | Use |
|---|---|
| `chunk_id`, `document`, `page` | Source reference shown to the student (e.g. `L03_p15`) |
| `text` | The only field indexed by any retriever |
| `n_words` | Length metadata |
| `slide_title`, `section`, `topic` | Display and clarification metadata, added in `issue-27-v1`; not indexed |

## 4.2 Versions and evaluation sets

Results in this report use three corpus versions (`docs/data_manifest.json`):
the **historical** Update 2 extraction; **`issue-4-v1`**, after a 97-page audit
corrected 62 passages; and **`issue-27-v1`** (frozen December 5), which added
formula/visual descriptions to 36 passages plus metadata. Every result below
names its version.

| Set (frozen in `issue-27-v1`) | Size | Use |
|---|---|---|
| `data/questions.csv` | 30 (15 direct, 15 paraphrased) | Development |
| `data/questions_heldout.csv` | 20 (10 direct, 10 paraphrased) | Held-out, never used for tuning |
| `data/qa_cases.csv` | 11 fixed-passage cases | Answer/refusal checks |

Each retrieval question has one gold slide. Three development wordings were
clarified in the `issue-4-v1` audit; gold slides did not change.

# 5. Features (text representation)

- **Keyword:** lowercase word tokens (`\b\w+\b`), set overlap count. No
  stopword removal or stemming.
- **TF-IDF:** lowercase unigrams, same token pattern, no stopword list,
  smoothed IDF, raw term frequency, L2 normalization. Vocabulary is 1,235
  terms on the historical corpus.
- **GloVe:** mean of pretrained 50-dimensional `glove-wiki-gigaword-50`
  vectors over in-vocabulary tokens, L2-normalized.
- **MiniLM:** `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243…`),
  384-dimensional contextual sentence embeddings, 256-token input window.

None of the models was trained or fine-tuned on our questions.

# 6. Algorithms and system

1. **Retrieval.** All four methods share one interface
   (`retrieval.build_retriever(method).search(question, top_k)`), rank by
   cosine similarity (keyword: overlap count), return only positive scores,
   and break exact ties by chunk ID. Every retriever reports its exact
   configuration for evaluation logs.
2. **App.** A local Streamlit UI lists the implemented methods, shows each
   result's rank, document, page, chunk ID, score and verbatim passage text,
   and rebuilds the index when the corpus bytes change.
3. **Grounded answers (final design, #48).** Free-text answers proved
   hard to keep within the evidence (Section 7.4), so the final design never
   shows model-written explanations:
   - *Draft.* Claude Haiku 5.5 (`claude-haiku-5-5`, thinking disabled,
     prompt `qa-v11-2026-12-08`) receives the question and the eligible
     retrieved passages and returns a draft with cited chunk IDs. Every ID is
     checked against the supplied passages. The draft text is never
     displayed.
   - *Evidence selection.* Claude Sonnet 5.5 (`claude-sonnet-5-5`, thinking
     `between_tools`, JSON-schema output) sees only the passages the draft
     cited and selects up to six exact quotations, plus an optional
     calculation.
   - *Checks in code.* Each quotation must be an exact substring of its
     cited passage. A calculation must use a formula quoted from the evidence
     and numbers that appear in it, and is computed locally with only
     +, −, ×, ÷ and parentheses. Any failed check returns
     `invalid_response`.
   - *Display.* The answer shows the full passage of each selected source
     once (so qualifications and caveats stay attached), labelled as reviewed
     course material including team transcriptions and notes, followed by any
     computed result. Refusals use one fixed local message rather than model
     text.

   Provider failures are reported separately from evidence judgements. The
   checker model and its thinking mode are separately configurable
   (`COURSELENS_LLM_CHECK_MODEL`, `COURSELENS_LLM_CHECK_THINKING`).
4. **Evidence floors.** Scores are not comparable across methods, so each
   method has its own floor, calibrated only on the development run
   `issue-15-dev`: keyword 3.0 shared words, TF-IDF 0.163, GloVe 0.776,
   MiniLM 0.412. Passages below the floor are dropped before any model is
   called.
5. **Clarification and follow-ups (#18).** A short generic question ("Can
   you explain naive Bayes?") is searched on its own; if the matching
   passages span at least three reviewed `topic` labels, the app offers up to
   four topics, each with its slide titles and pages, instead of answering. A
   "not covered" check stops dense retrievers from offering NLP topics for
   off-course subjects. After a choice, retrieval is restricted to that topic.
   Short dependent follow-ups ("How is it smoothed?") are re-searched with the
   anchor question and topic. Follow-up state (`SessionContext`) holds the
   corpus identity, method, anchor question, topic, follow-up count and last
   source IDs, and the app keeps the last answer in Streamlit session state
   for display. That state is not sent to the model: `answer_text()` turns
   the follow-up into a self-contained question, and the QA call receives
   only that question and freshly retrieved passages (`history` stays
   `None`), so earlier answers are never used as evidence. Context resets after three follow-ups, a topic
   switch, a method or corpus change, or "Start over".

# 7. Results

Scoring: **Top-1** = gold chunk at rank 1; **Top-3** = gold chunk in ranks
1–3. Exact chunk ID only.

## 7.1 Historical baseline (Project Update 2) — not a current result

TF-IDF on the **historical corpus and original question wording**, code
revision `81a37d0`, saved in `results/tfidf_metrics.json` and
`results/tfidf_predictions.csv`:

| Group | Top-1 | Top-3 |
|---|---:|---:|
| All (30) | 8/30 (26.7%) | 16/30 (53.3%) |
| Direct (15) | 6/15 (40.0%) | 12/15 (80.0%) |
| Paraphrased (15) | 2/15 (13.3%) | 4/15 (26.7%) |

Reproduced exactly from `81a37d0` during the Issue #4 audit and again under
#13 (`docs/retrieval.md`). These figures describe the Update 2 baseline only.

## 7.2 Audited-data checks (development only, not a comparison)

After the Issue #4 audit, the historical TF-IDF script was rerun on the
audited `issue-4-v1` corpus (`docs/data_review.md`):

| Inputs | Top-1 | Top-3 |
|---|---:|---:|
| Historical corpus, historical questions | 8/30 | 16/30 |
| Audited corpus, historical questions | 9/30 | 20/30 |
| Audited corpus, audited questions | 9/30 | 19/30 |

These were sanity checks after a data correction on exposed development
questions. They predate `issue-27-v1` and are superseded by Section 7.3.

## 7.3 Final comparison (run IDs `issue-15-dev`, `issue-15-heldout`)

Corpus `issue-27-v1` (91 chunks), question-file hashes recorded in
`results/issue-15-manifest.json`, code
`1de8c83`, clean worktree, settings fixed before either run. Source:
`results/issue-15-comparison.md`, `results/issue-15-manifest.json`.

**Development (30 questions)**

| Method | Top-1 | Top-3 | Direct Top-3 | Paraphrased Top-3 |
|---|---:|---:|---:|---:|
| Keyword | 10/30 (33.3%) | 16/30 (53.3%) | 12/15 | 4/15 |
| TF-IDF | 11/30 (36.7%) | 17/30 (56.7%) | 12/15 | 5/15 |
| GloVe | 6/30 (20.0%) | 11/30 (36.7%) | 5/15 | 6/15 |
| MiniLM | **15/30 (50.0%)** | **20/30 (66.7%)** | 13/15 | 7/15 |

**Held-out (20 questions)**

| Method | Top-1 | Top-3 | Direct Top-3 | Paraphrased Top-3 |
|---|---:|---:|---:|---:|
| Keyword | 6/20 (30.0%) | 8/20 (40.0%) | 6/10 | 2/10 |
| TF-IDF | 7/20 (35.0%) | **11/20 (55.0%)** | 7/10 | 4/10 |
| GloVe | 2/20 (10.0%) | 3/20 (15.0%) | 0/10 | 3/10 |
| MiniLM | **8/20 (40.0%)** | 10/20 (50.0%) | 8/10 | 2/10 |

**Reading the results.**

- MiniLM was best on development at both cutoffs and best at held-out Top-1.
  TF-IDF was one hit ahead at held-out Top-3, so neither method clearly wins
  on unseen questions.
- Static GloVe averaging was weakest overall and missed all 10 held-out direct
  questions in the top three.
- Paraphrased questions were harder than direct ones for keyword, TF-IDF
  and MiniLM. GloVe was the exception: its paraphrased Top-3 exceeded its
  direct Top-3 on development (6/15 vs. 5/15) and held-out (3/10 vs. 0/10).
  MiniLM's paraphrase advantage on development did not carry over to
  held-out (2/10 at Top-3).
- One held-out question is worth 5 points overall and 10 points within a
  subgroup, so one-hit gaps are not meaningful differences.

## 7.4 Grounded-answer evaluation (#16, #48)

### Free-text answers (history)

Source: `docs/report_evaluation.md` and `results/qa_review/real_provider/`.
Cases: `data/qa_cases.csv`, corpus `issue-27-v1`. Claude Haiku 5.5, fixed
passages (retrieval, evidence floors and history bypassed), judged by Krishna
and adjudicated with Paria on PR #46.

| Measure | v1, no thinking, 500 tok (`064857Z`) | v1, default thinking, 1500 tok (`070026Z`) | **v2, no thinking, 1500 tok (`071725Z`)** |
|---|---:|---:|---:|
| Status matches | 10/11 | 8/11 | **11/11** |
| Supported answers | 4/4 | 3/4 | **4/4** |
| Appropriate refusals | 6/7 | 5/7 | **7/7** |
| Citation passes | 4/4 | 3/4 | **4/4** |
| Answers with unsupported claims | 1/5 | 1/5 | **0/4** |
| Provider/runtime errors | 0/11 | 1/11 | 0/11 |

Run IDs are the `grounding_20261207T…Z` records in `qa/runs/`. Both v1 runs
inferred an add-k value from an add-one example (QA07); v2 declined. QA06
was answered by the app's local empty-input refusal, with no model call, and
is included in the 7/7 refusal count. All 11 cases were exposed during prompt
tuning and no held-out QA cases were evaluated. The runs also differ in
thinking and token settings, so they cannot isolate the prompt change.

In a full conversation the v2 design failed. In the recorded #18 demo
(`qa/runs/guidance_tfidf_20261208T084150Z.json`, TF-IDF, top-k 3, git
`c47ea8f`), routing passed 4/4 turns and source metadata matched 6/6, but
**only 1 of 3 answers was fully supported**. A follow-up said a zero
probability "can break the classifier", and a topic-switch answer made an
unqualified zero-probability claim; the cited slides state neither. Two
mocked probes checked routing only, with zero model replies.

Issue #48 then ran predeclared live regression tests on these exposed cases
(`qa/runs/v3_…` to `v10_regression_20261208/`, all attempts kept). Prompt
rules alone (v3–v4) and an LLM support checker (v5–v10) did not remove the
unsupported additions. Krishna's independent review of v3, for example,
found 8/12 answers fully supported and 0/3 topic switches supported, against
11/12 in the initial review. v9 failed on checker configuration (HTTP 400)
rather than judgement.

### Final design: verified passages (v11)

Live run `qa/runs/v11_regression_20261208/` at clean revision `1c97f9f`,
corpus `issue-27-v1`, configuration as in Section 6: 18 predeclared
scenarios (three repeats each of a topic selection, a follow-up, a topic
switch, a recall calculation (QA02) and an unsupported question (QA04), plus
the three historical bad drafts replayed), 30 provider calls, no errors,
retries or extra runs. Display context was then corrected and the saved
selections re-rendered offline (`qa/runs/v11_context_replay/`, revision
`be933ae`, zero provider calls).

| Measure | Initial review (Paria) | Independent, live v11 (Krishna) | **Independent, context replay (Krishna)** |
|---|---:|---:|---:|
| Expected statuses | 18/18 | 18/18 | **18/18** |
| Fully supported, fully cited answers | 15/15 | 12/15 | **15/15** |
| Recall calculation (7 / (7 + 13) = 0.35) | 3/3 | 3/3 | **3/3** |
| Appropriate refusals | 3/3 | 3/3 | **3/3** |
| Historical overclaims removed | 3/3 | 3/3 | **3/3** |
| Exact quotations / source references | 52/52, 28/28 | 52/52, 28/28 | **28/28 sources** |

Krishna's live-run review failed three answers (scenarios 1, 7 and 18): a
shortened L04_p13 quotation dropped "In the slide's Laplace-smoothed Naive
Bayes example", turning a slide-specific step into a general rule. Showing
each source's full passage fixed all three. **These are exposed regression
cases, and the 15/15 result is an offline re-rendering of saved selections,
not a new live or held-out evaluation.** The final design was not rerun on
the 11 fixed cases in `data/qa_cases.csv`.

## 7.5 Retrieval error analysis (#17)

Summarised from `docs/report_evaluation.md`; all cases come from the saved
`issue-15-dev`/`issue-15-heldout` predictions.

![Top-1 and Top-3 by method and split. Redrawn at page size from the saved `issue-15-dev`/`issue-15-heldout` metrics with `evaluation/plot_results.py`; same data as `results/figures/retrieval_overall.png`.](figures/retrieval_overall.png){width=100%}

- **MiniLM's development gains** were on questions like Q21 and Q24, where
  it ranked the gold slide first: the distinctive-terms and stopwords slide
  (L04 p. 15) for "common filler words", and the "solid / not solid"
  negation example (L04 p. 26). TF-IDF returned generic Naive Bayes and
  definition slides. A plausible explanation is that contextual embeddings
  link everyday wording to the teaching example; the records do not confirm
  the cause.
- **TF-IDF's held-out Top-3 lead** (one hit) came from two paraphrases, H07
  and H09, where exact shared words with the gold slide ("time", "scores",
  "tasks") were plausible cues. MiniLM alone found the direct trigram
  question H02.
- **GloVe** lost almost no query tokens to its vocabulary, yet missed all 10
  held-out direct questions at Top-3 (e.g. H15, where the other three methods
  found the pseudocode slide L04 p. 33 first). Averaging static vectors with
  common words included may dilute technical cues; this is a hypothesis.
- **Exact-ID near misses.** On H14 (gold L04 p. 31) all four methods ranked
  the supporting slide L04 p. 30 first; MiniLM and TF-IDF also retrieved the
  gold slide, at ranks 2 and 3. On H18 (gold L04 p. 17) all four methods
  missed the gold slide; p. 20 corroborates the scores, while pp. 16–17
  explain the calculation.
- **True misses.** On H19 every method missed the 0.5 decision-threshold slide
  (L04 p. 29). MiniLM returned evaluation slides instead (L04 pp. 38–40).
- **MiniLM truncation.** 9/91 passages exceed 256 tokens. For H02 and H05
  the truncated LaTeX fell after the explanatory text, and MiniLM still
  ranked the gold first; the effect of truncation on ranking overall is
  unresolved.

**Historical vs. final TF-IDF (development).** Update 2: 8/30 Top-1, 16/30
Top-3. `issue-15-dev` on `issue-27-v1`: 11/30 and 17/30. Both the passages and
three question wordings changed between these runs, so the difference is not
attributable to any single change.

# 8. How Update 2 feedback was addressed

**Formula and visual extraction.** The original PDF extraction lost image
formulas, flattened tables and detached chart labels. Two audits fixed this:

- Issue #4 compared all 97 pages against rendered slides and corrected 62
  text rows (equations, tables, diagrams, mixed columns).
- Issue #27 enriched 36 passages, 32 of them with inline LaTeX (e.g. add-one/add-k, perplexity,
  Good-Turing, Kneser–Ney, sigmoid, BCE, TF-IDF, precision/recall/F1) plus
  plain-English readings, and documented slides whose printed numbers are
  inconsistent instead of silently "correcting" the lecture.

Remaining limits: the system retrieves reviewed text, not slide images; fine
layout and some plot detail are lost; the second reviewer checked only the
changed formulas, so page-level provenance relies on the author audit; and
the reviewer's local PDFs had different hashes from the audited copies.

**Clarification of broad queries.** Implemented in #18 (Section 6, step 5)
on top of the 26 editorial `topic` labels added in `issue-27-v1`. In the
historical v2 fixed-passage evaluation, the QA layer also refused a question
its passages left ambiguous (case QA11); the final v11 fixed-passage controls
were QA02 and QA04 only.
Remaining limits: broad and follow-up detection are rule-based, so unusual
phrasings are searched as ordinary questions; topics are editorial labels, not
slide headings; some narrowed topics fall below the evidence floor and
correctly yield insufficient evidence;
and in the recorded v2 conversation routing was correct but 2 of 3 answers
contained unsupported claims, which led to the final verified-passage design
(Section 7.4).

# 9. Limitations

- **Small evaluation sets.** 30 development and 20 held-out questions; one
  held-out question moves the overall score by 5 points.
- **Exact-ID scoring.** One gold slide per question; a relevant neighbouring
  slide (e.g. a summary slide) counts as a miss.
- **Two lectures only.** Results may not hold for other courses or materials.
- **Text-only slides.** Visual content is represented by reviewed text
  descriptions.
- **MiniLM window.** 9 of 91 passages exceed 256 tokens and are truncated for
  embedding (full text is still displayed).
- **Answers are selected passages, not explanations.** The final design
  shows verified slide passages and computed results, so it is safer but
  less explanatory, and longer when passages are long. It needs two model
  calls per answer.
- **Some checks are partial.** Code verifies that quoted numbers appear in
  the evidence, not which variable each binds to (all recorded recall
  calculations bound TP = 7 and FN = 13 correctly). It verifies that quotes
  exist, not that the chosen passages are the most relevant.
- **Displayed text includes team annotations.** The audited corpus contains
  team transcriptions and notes as well as lecture wording; answers are
  labelled accordingly.
- **QA evaluation is narrow.** The final design was tested on 18 exposed
  regression scenarios with one answer model and one checker, all from the
  Anthropic API; its 15/15 result comes from an offline re-rendering. No
  held-out QA cases were evaluated.
- **Clarification and follow-ups** are rule-based, capped at three follow-ups, and tested only on scripted examples.

# 10. Future work

- Evaluate clarification with real student questions and replace the
  rule-based broad/follow-up detection with a learned classifier.
- Try multimodal retrieval that gives the generator slide images, as
  *From Slides to Chatbots* found helpful.
- Hybrid retrieval combining TF-IDF and MiniLM scores, tuned only on
  development data.
- A held-out QA set for the verified-passage design.
- Highlight the verified excerpt inside each displayed passage, and check
  value-to-variable bindings in calculations.
- Larger question sets with multiple acceptable slides per question.
- Extend to more lectures and to transcripts.

# References

1. Feng, T., Liu, S., and Ghosal, D. (2024). *CourseAssist: Pedagogically
   Appropriate AI Tutor for Computer Science Education.* SIGCSE Virtual 2024
   poster. arXiv:2407.10246.
2. Mitra, C., Miroyan, M., Jain, R., Kumud, V., Ranade, G., and Norouzi, N.
   (2024). *RetLLM-E: Retrieval-Prompt Strategy for Question-Answering on
   Student Discussion Forums.* AAAI 2024. doi:10.1609/aaai.v38i21.30368.
3. Dinh, T. A., Schumacher, P. N., and Niehues, J. (2026). *From Slides to
   Chatbots: Enhancing Large Language Models with University Course
   Materials.* Proceedings of NSLP @ LREC 2026, pp. 168–179. arXiv:2510.22272.
4. Pennington, J., Socher, R., and Manning, C. D. (2014). GloVe: Global
   Vectors for Word Representation. EMNLP 2014.
5. Reimers, N., and Gurevych, I. (2019). Sentence-BERT. EMNLP-IJCNLP 2019.
   Model: `sentence-transformers/all-MiniLM-L6-v2`.
