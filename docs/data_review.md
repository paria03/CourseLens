# Lecture corpus audit

Issue [#4](https://github.com/paria03/CourseLens/issues/4) reviewed the corpus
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
the included slides, so all six exclusions are retained. Both corpus versions
have zero exact duplicate passages after normalizing case and whitespace.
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
  count. The audit leaves the page 52 formula and passage unchanged.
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
This candidate keeps the current headers and leaves metadata and any ranking
use of it for coordination through issue #1.

[The question review](question_review.md) records the evidence and alternatives
for every gold page and explains the three wording changes. All 30 questions
remain in the development set, with 15 direct and 15 paraphrased. No gold IDs
or label metadata changed. The original exact-ID scoring rule is unchanged.

## Freeze and reproducibility

[The manifest](data_manifest.json) identifies version `issue-4-v1` as the
local freeze candidate and records raw-byte SHA-256 hashes and data-row counts
without headers. The two CSVs retain their original CRLF record endings.
Recompute with `shasum -a 256 data/chunks.csv data/questions.csv` and validate
with `python -m unittest discover -s tests -v`.

The team freeze announcement in issue #1 is pending owner review and
authorization. Once announced, changes require coordination, a new version
and hashes, a rebuilt index, and reruns of every affected method. Krishna
owns the corpus and label files.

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
