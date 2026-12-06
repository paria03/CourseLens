# Lecture corpus audit

The historical Issue [#4](https://github.com/paria03/CourseLens/issues/4) reviewed the corpus
and development labels as of December 3, 2026 (Pacific time). The source PDFs
were `03 - Language Models (1).pdf` (55 pages) and
`04 - Statistical Task Classification.pdf` (42 pages). The Lecture 3 download
suffix is local. Its bytes match the separately available
`03 - Language Models.pdf`, and the CSV keeps that canonical source name.
[The manifest](data_manifest.json) records both PDF fingerprints.

## Coverage and exclusions

The audit compared each existing passage with the text and rendered image of
its PDF page. It inspected all 97 PDF pages, including equations, table headers
and cells, plot axes and callouts, and side-by-side examples. The corpus retains
one passage per included slide, in the original order. IDs and one-based PDF
page numbers agree, and all CSV source names and gold links were verified.

| Source | PDF pages | Chunks before → after | Text rows corrected | Excluded pages |
|---|---:|---:|---:|---|
| Lecture 3 | 55 | 52 → 52 | 34 | 1, 2, 26 |
| Lecture 4 | 42 | 39 → 39 | 28 | 1, 2, 24 |
| Total | 97 | 91 → 91 | 62 | 6 |

- Lecture 3 page 1 and Lecture 4 page 1 are cover slides.
- Lecture 3 pages 2 and 26 repeat the orientation map, respectively highlighting
  language models and the perplexity/smoothing section.
- Lecture 4 pages 2 and 24 repeat the orientation map, respectively highlighting
  Naive Bayes/TF-IDF and logistic regression/classifier evaluation.

These six pages provide navigation and titles. The instructional evidence is on
the included slides, so all six exclusions are retained. Both Issue #4 corpus versions
had zero exact duplicate passages after normalizing case and whitespace.
Recaps, reused examples, and related slides are intentional and preserve distinct
source references. The remaining 29 passages were retained as written.
The established word count is `len(text.split())`. The range and median moved
from 8–126 and 66 to 8–113 and 67.

## Corrections by slide

The passage text uses readable notation and short descriptions where the PDF
image provides the evidence. Sparse tables identify the applicable row and
column in prose. Chart descriptions capture the instructional comparison.
Decorative imagery and unreadable or unreliable chart values were left out.
This is a searchable text representation of the slides.

### Lecture 3

| Slide pages | Change and reason |
|---|---|
| 5, 8, 10 | Restored the nonfluent language example, kept the probability examples while omitting the misleading strict range, and clarified the comparison between the two equal-scoring unigram examples. |
| 11, 13 | Explained the overlap in the diagrams and separated the probability definitions from the example texts. |
| 14–16 | Repaired the chain rule's flattened indices, clarified which history belongs to each model in the Markov table, and reattached the sentence-boundary examples to the start/end definitions. |
| 17–19 | Restored the missing bigram and trigram probability equations. Serialized the bigram count and conditional probability matrices by previous and next token so counts and probabilities kept their labels. |
| 22, 25 | Matched each generation example to its own model and restored the image-only Bayes' rule equation with its likelihood, prior, posterior, and normalization labels. |
| 28–29 | Distinguished the training sentences from the unseen pattern and unseen word types. Restored both perplexity equations and the zero-probability example. |
| 31–34 | Mapped the smoothing bars to the correct before/after values. Restored the add-one equation where it appears and rebuilt the partial counts in the two Laplace exercises. |
| 36–40 | Clarified the vocabulary-size effect using the denominator shown in the lecture, restored the add-k and perplexity equations, reattached the exercise counts, and described the training/validation/test diagram and the difference between an unseen pair and an out-of-vocabulary word. |
| 43, 45–49 | Described the Zipf curve, reattached the Good-Turing example counts and values, restored the unseen-mass and adjusted-count formulas, and explained the fitted-curve and interpolation visuals. Preserved the printed absolute-discounting formulas with the observed-count context. |
| 50–52 | Retained the lecturer's caveat about the chart's claimed provenance, restored the context-probability comparison and Kneser-Ney equations, and tied the examples to their own table rows. |
| 54 | Converted the flattened smoothing comparison back into one description per method. |

### Lecture 4

| Slide pages | Change and reason |
|---|---|
| 3–7 | Repaired mixed email columns, captured the thumb and class annotations, grouped the binary and multiclass examples, and kept the sentiment labels attached to their example reviews. |
| 9–13 | Restored Bayes' rule, its document-class form, the bag-of-words likelihood, the class choice calculation, and the unambiguous class-prior example. Reconnected the explanation of miscalibration and retained the well-supported add-one explanation on page 13. |
| 16–22 | Restored term-frequency, basic IDF, multiplication for TF-IDF, and smoothed IDF notation. Reconstructed table relationships, the log chart, and the highlighted TF-IDF comparisons. Page 20 gives verified examples from the printed tables. |
| 26 | Matched the labels and negation callouts to the correct movie examples. |
| 28–31 | Restored the sigmoid equation, token IDs and labels, and the binary cross-entropy equation and class-term explanation. |
| 32 | Retained the explanation of feature weights, bias, the sigmoid, and binary cross-entropy. Omitted the closed-form cost table from the searchable passage. |
| 35 | Restored both constraints and described the L1 diamond and L2 circle. Each weight-shrinkage claim is attached to the relevant constraint. |
| 39–42 | Restored the structure of the confusion matrix, precision/recall equations, both F1 equations and the heatmap takeaway. Reattached the summary bullets to their model or metric headings. |

### Source caveats

- Lecture 3 page 8 prints `0.0 < P(A) < 1.0` in the event-probability row
  and gives `P(Ω) = 1` in the same table. Pages 28–29 show a zero-probability
  event in the unsmoothed model. The searchable passage omits the strict
  range and retains page 8's own examples of probability 1 and 2/9.
- Lecture 3 page 48 describes subtracting a discount from an observed count.
  Page 49 carries the same subtraction into interpolation and leaves the
  zero-count case unspecified. The two passages preserve the equations as
  printed and tie the subtraction to the observed-count context. Page 52's
  Kneser–Ney equation explicitly uses `max(c - d, 0)` for its discounted
  count. The Issue #4 audit left the page 52 formula and passage unchanged.
- Lecture 3 page 50 itself questions whether the chart counts came from the
  stated corpus. The chunk retains the lecture's context examples and the
  warning. No numeric chart values were copied.
- Lecture 4 page 11 labels a word-given-class expression while using a word
  count across classes. Page 13 repeats the denominator pattern and claims a
  bound that the printed equation does not establish. The corpus retains the
  observed example counts, the class-prior equation, and the supported
  smoothing idea that adding one avoids a zero numerator. It does not present
  these expressions as validated general estimators or supply replacements.
- Lecture 4 page 20 includes printed cells that do not follow the shown
  multiplication. For example, the “chase” row shows 0.046 from 0.143 and
  0.176. The chunk describes supported examples from the table.
- Lecture 4 page 32 places a closed-form cost table using XᵀX and Xᵀy beside
  the logistic-regression explanation. The solving-cost row also conflicts
  with the printed overall cost. The searchable passage omits the table
  because the slide does not establish those operations as a solution for
  binary logistic regression. The passage retains the verified explanation
  above the table.

## Metadata and question labels

Explicit slide titles and section labels could help the app display sources and
offer broad-query refinement. The shared adapter permits optional fields, but
only passage text contributes to ranking. Several slide titles are generic
prompts or captions, and a useful topic taxonomy would need review. The
orientation pages support coarse groupings, but do not label every slide.
Issue #4 kept the original headers. Issue #27 adds the agreed fields without indexing them; see the follow-up audit below.

[The question review](question_review.md) records the evidence and alternatives
for every gold page and explains the three wording changes. All 30 questions
remain in the development set, with 15 direct and 15 paraphrased. No gold IDs
or label metadata changed. The original exact-ID scoring rule is unchanged.

## Freeze and reproducibility

The current [manifest](data_manifest.json) preserves the historical
`issue-4-v1` version and hashes and records the frozen `issue-27-v1` version.
The development and corpus CSVs retain their original CRLF record endings.
Recompute with `shasum -a 256 data/chunks.csv data/questions.csv` and validate
with `python -m unittest discover -s tests -v`.

Issue #4 was approved and merged in PR #26, and the `issue-4-v1` freeze
was [announced in issue #1](https://github.com/paria03/CourseLens/issues/1#issuecomment-7395850404)
on December 3. See the Issue #27 freeze below.
Changes require coordination, a new version and hashes, a rebuilt index,
and reruns of every affected method. Krishna owns the corpus and label files.

### Historical baseline and audit check

The tracked `results/tfidf_metrics.json` and `results/tfidf_predictions.csv`
are the original Project Update 2 results. The unaffected files at
`81a37d016730a0333076d6c4f6fb232de7d889e2` contain the historical CSVs
identified by the manifest. To reproduce, export that commit into a temporary
directory, install its `requirements.txt`, and run its
`python evaluate_tfidf.py`. This evaluator writes results beside itself.
The audit reran it using Python 3.13.17 and scikit-learn 1.9.1. The metrics
JSON matched byte for byte. The prediction CSV matched after normalizing
record endings, because the tracked copy uses LF and the writer emits CRLF.

| Local reproducibility run | Top-1 | Top-3 |
|---|---:|---:|
| Historical corpus and prompts | 8/30 (26.7%) | 16/30 (53.3%) |
| Audited corpus with historical prompts | 9/30 (30.0%) | 20/30 (66.7%) |
| Audited corpus and audited prompts | 9/30 (30.0%) | 19/30 (63.3%) |

The corpus-only change altered 25 of the 30 top-three ranking lists, since
changes to the passage text also affect corpus-wide IDF. With the audited
corpus fixed, the Q05 wording clarification dropped its gold slide out of the
top three, the Q07 clarification moved its gold slide to rank one, and the
Q06 hit flags stayed the same. These are development-set checks run after
the evidence-based audit. They do not replace the historical results and are
not a cross-model comparison.

The earlier corrections to Lecture 3 page 5 and Lecture 4 page 32 changed the
audited top-three rankings for Q01 and Q15 and reduced the TF-IDF vocabulary
from 1,232 to 1,224 terms. That revision preserved the hit counts.

The subsequent source clarifications on Lecture 3 pages 8, 48, and 49 changed
the audited top-three rankings for Q05, Q21, and Q24. The vocabulary increased
from 1,224 to 1,230 terms. Q24's unchanged gold chunk fell out of the top
three, reducing both audited-corpus runs by one Top-3 hit. Top-1 counts
stayed the same.


## Issue #27 follow-up audit — December 4, 2026 (Pacific time)

The two supplied PDFs match the original SHA-256 fingerprints and page counts.
Compared the existing 91 passages against the corresponding source pages,
including the rendered equations, diagrams, tables and actual titles. The six
cover/orientation exclusions remain unchanged. The earlier Issue #4 audit is
retained above, and `issue-27-v1` builds on it. No gold labels,
question wording, QA cases, chunk IDs, page/document fields or historical
benchmark outputs were changed. No retrieval results were used to choose edits.

| Source | PDF pages | Included chunks | Text enriched | Metadata added |
|---|---:|---:|---:|---:|
| Lecture 3 | 55 | 52 | 20 | 52 |
| Lecture 4 | 42 | 39 | 16 | 39 |
| Total | 97 | 91 | 36 | 91 |

### Formula and visual changes

The existing readable plain-text notation is preserved. Added LaTeX is stored
as literal `\(...\)` inline math in passage `text`, accompanied by plain-English
interpretation. It is searchable text, not a new rendering or math parser.
Where a printed formula was expanded into equivalent compact notation (such as
a product or a set cardinality), the surrounding prose identifies the meaning.

| Source pages | Added or clarified evidence |
|---|---|
| L03 9, 12–14, 17 | Unigram count estimate, event/word chain rules, conditional probability and bigram/trigram count fractions. |
| L03 20 | Distinguishes the slide's rounded bigram products from the equal exact fractions implied by the toy counts; keeps printed values. |
| L03 25, 29 | Bayes rule with diagram labels; sequence and bigram perplexity equations and the zero-probability case. |
| L03 32, 34, 37–38 | Add-one/add-k fractions and the two formulas displayed in the perplexity exercise; no exercise answers invented. |
| L03 42–44 | Weighted interpolation, Zipf inverse-rank curve, and mapping token counts to frequency-of-frequency counts. |
| L03 46, 48–49 | Good-Turing unseen mass/adjusted counts, the fitted count trend, absolute discounting and labeled interpolation terms. |
| L03 51–52 | Normalized distinct-bigram context probability and the three Kneser–Ney expressions, including the zero floor and successor-count weight. |
| L04 9–11, 13 | Bayes classifier, independent-token likelihood and argmax, class prior, and explicit limits of the suspect word-likelihood/smoothing formulas. |
| L04 16, 19–20, 22 | Normalized TF, IDF, TF-IDF product, logarithm plot, verified table rows and alternative TF/smoothed IDF formulas. |
| L04 28–31 | Sigmoid and weighted feature input, midpoint of the plot, grouped BCE expression, and caution about the example's log-column labels. |
| L04 33, 35 | Gradient update and the two convergence checks; L1/L2 constraints and the contour/feasible-region geometry. |
| L04 40–41 | Precision and recall fractions, both F1 forms and the heatmap axes. |

The original visual descriptions on other pages remain sufficient for the
instructional comparisons (including L03 11, 13, 18–19, 22, 31, 39–40,
45, 47, 50, 54 and L04 3–7, 17–18, 21, 26–27, 39). Decorative images,
non-instructional portraits/logos and unreadable plot details were not added.
The code does not process slide images at query time; it retrieves the reviewed
text. Equations and figures may still lose fine layout, typography or detail.

### Additional source caveats

- L03 p20 prints rounded intermediate probabilities. Exact counts from the
  toy example give both sentences probability 1/3. The passage explicitly
  distinguishes printed approximations from the derived exact values.
- L03 p49 prints the observed-count subtraction without a zero floor. It
  remains as printed and is not represented as a complete zero-count rule.
  For p51–52, the context probability is written as a ratio of distinct
  observed bigram sets, as described by p51, rather than copying ambiguous
  summation typography in the p52 denominator. This is equivalent to summing
  distinct predecessor counts across successor types.
- L04 p11 and p13 use the across-class word count denominator; the latter also
  prints a questionable lower bound. Those expressions are still not presented
  as valid general Naive Bayes word-likelihood formulas. No external estimator
  is substituted. The unambiguous prior formula and smoothing idea are retained.
- L04 p20 includes inconsistent printed products (e.g. chase and hide) and a
  missing park product. Verified gardens, balls and dogs rows are represented;
  inconsistent or absent cells are not treated as correct calculations.
- L04 p22 labels a raw-count variant as prior examples, although p17's worked
  table uses length-normalized TF. The passage notes the distinction.
- L04 p30–31 show BCE as a negative mean. The transcription explicitly groups
  both log terms under the sum. On p31 the two worked log-column headings appear
  reversed: for predicted value 0.3140, -0.3769 is approximately log(1-0.3140).
  The passage uses the annotated class-term equation, not the swapped labels;
  the selected log terms are before the leading minus sign. The loss description
  avoids the slide's imprecise claim of exponential growth.
- L04 p32's questionable closed-form cost table remains excluded, as does
  numeric evidence from the unreliable chart on L03 p50. These are documented
  limits, not claims that the original lectures have been corrected.

### Metadata handoff

Both affected owners accepted `slide_title`, `section` and `topic` in
[Issue #27](https://github.com/paria03/CourseLens/issues/27#issuecomment-7405995530)
([UI acceptance](https://github.com/paria03/CourseLens/issues/27#issuecomment-7428091336)).

- `slide_title`: actual title visible on the source slide, with typography
  normalized (ligatures and ellipses). Generic titles remain generic; an unclear
  title would be blank. All 91 included slides have identifiable titles.
- `section`: broader lecture section, based on orientation slides and the
  content sequence. Lecture 3 uses Language Models (23) and Perplexity /
  Smoothing (29). Lecture 4 uses Naive Bayes (12), TF-IDF (9), Logistic
  Regression (12), and Evaluating Classifiers (6).
- `topic`: editorial topic labels grouped by related slide content, for
  clarification choices. These 26 distinct labels are not asserted to be
  verbatim headings. The labels are based on the slides, not on questions or
  benchmark rankings. For example, L03 p17 belongs to Markov assumption and
  n-gram estimates; L04 p35 belongs to Regularisation.

The metadata columns are optional for retrievers and retained for display;
only `text` is indexed. Explicit blanks in optional cells are legal. The
current audited corpus has all three fields filled; older CSVs can omit them.
LaTeX changes are real changes to indexed text: they can change tokenization,
vocabulary, IDF and semantic vectors. No ranking invariance is assumed for
text edits. Metadata-only edits must not change rankings.

### Evaluation evidence and freeze

Rechecked the 30 development questions and 20 held-out questions against
source-page evidence and unchanged gold links, and the 11 QA cases against
supplied/withheld passage IDs and the source content. No question files changed.
The new context-probability, BCE and TF-IDF text makes the formula/table
interpretations more explicit without changing the expected labels. L04 p20
now includes the gardens row, so the historical H18 evidence note in
`question_review.md` about its omission applies to `issue-4-v1` only; its
primary p17 gold is unchanged. The p31 warning confirms the historical H14
caveat. The QA07 add-k value, QA08 circular constraint, and QA09 feature pairing
remain absent from their respective supplied passage sets; QA10/QA11 still
have their intended context distinction. No held-out retrieval or QA generation
was run. Issue #5's datasets were approved and merged in PR #28. The historical
question review records that earlier checkpoint.

The manifest records the 91 chunks, 30 development questions, 20 held-out
questions and 11 fixed QA cases, and all raw-byte hashes. Only the corpus hash
changes from the preceding dataset version; the three question/case files are
byte-identical. Paria [approved PR #36](https://github.com/paria03/CourseLens/pull/36#pullrequestreview-6202247437)
after reviewing `48afb263952f62a7b4fe4ed5b641644408ee4440`. PR #36 merged
into `main` on December 5, 2026, at
`55287b587e9cf3f2318e5c6a45bfec5b5eab7637`. The `issue-27-v1` freeze was
[announced in issue #1](https://github.com/paria03/CourseLens/issues/1#issuecomment-7447771843).

Paria checked the changed formulas and metadata for consistency with the
prior audit and did not independently repeat the full 97-page visual audit.
The local lecture PDFs available to Paria had different SHA-256 hashes from
the exact source copies recorded in the manifest. Those exact copies were
unavailable during review, so page-for-page source provenance relies on the
documented author audit.

Final retrieval compatibility sign-off under
[#13](https://github.com/paria03/CourseLens/issues/13) remains pending.
Official #15 comparisons use the frozen corpus after that sign-off.
Rebuild each retriever and any corpus-derived cache against the finalized
corpus. Keep model weight
caches separate from corpus indexes; the pinned pretrained weights do not need
redownloading merely because the corpus changes. Preserve historical runs and
record the corpus/question version for new runs.

Validation command: `python -B -m unittest discover -s tests -p 'test_evaluation_corpus.py' -v`.

During the author audit, six corpus audit tests passed. In a
separate integration copy of PR #34 (`95b4e700b0619156c5c53c5110f5e17700a258ed`)
with PR #31 (`3d5f2311bd39a9d9ecce4f80d174210a4af812d9`), the full combined
suite passed 77 tests using `python -B -m unittest discover -s tests -v`.
The environment used Python 3.13.5, scikit-learn 1.8.0, NumPy 2.3.5,
SciPy 1.17.0, Gensim 4.4.0 and smart-open 7.6.1, not the team's pinned
installation. The actual keyword and TF-IDF implementations and a GloVe
retriever using small synthetic vectors built both old and new CSVs. Six
functional queries confirmed exact score/ranking invariance when only metadata
was added, and results from the enriched corpus returned the three fields.
Legacy TF-IDF search/adapter equivalence passed in the regression suite.
Paria's PR #36 review also verified that the keyword, TF-IDF, pretrained GloVe
and pinned MiniLM retrievers could build and search the enriched corpus. The
review flagged that PR #35's 256-token MiniLM input limit truncates
nine enriched passages (L03 p17, p29, p38, p48, p49, p52 and L04 p16, p22,
p31). Their full lengths range from 260 to 415 model tokens. Record the
input-window decision before final comparisons. If the setting changes,
invalidate affected caches and rerun the affected methods.
