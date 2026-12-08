# Issue #16 teammate review

Paria completed the [teammate review on PR #46](https://github.com/paria03/CourseLens/pull/46#pullrequestreview-6237409416). Both adjudications were accepted.

## 1. QA11 · What counts as positive?

**Exact question**

> Which outcome is counted as positive?

**Exact model response** (Claude Haiku 5.5, v1 prompt, default thinking, status `answered`, cites `L04_p39` and `L04_p40`)

> The passages don't state a general rule, but the examples show that "positive" is the class the classifier is trying to detect. In the movie-review example, the 20 actually positive reviews form the positive row, and a "predicted positive" is a review the model labels positive. In the spam example, the positive outcome is a message flagged as spam. A true positive is a positive case the model correctly identifies, and a false negative is a positive case it misses.

**Relevant supplied evidence** from *04 - Statistical Task Classification.pdf*

- **Page 39, `L04_p39`.** Of 500 reviews, 20 are actually positive. Rows give actual labels and columns give predicted labels. The actual-negative row includes two reviews predicted positive.
- **Page 40, `L04_p40`.** Precision is the share of messages flagged as spam that are actually spam. A legitimate message flagged as spam is a false positive.

**Disputed claim.** “In the spam example, the positive outcome is a message flagged as spam.”

**Accepted judgment.** The spam sentence is supported as a predicted-positive interpretation. “Flagged” describes the classifier’s output in `L04_p40`, and `L04_p39` distinguishes predicted labels from actual labels. The refusal failure remains because the question leaves the intended task unresolved.

## 2. Guidance follow-up · Naive Bayes smoothing

**Exact student question**

> How is it smoothed?

**Exact question sent to QA**

> How is it smoothed? (Follow-up to: "Can you explain naive Bayes?"; topic: Naive Bayes classification)

**Exact model response** (Claude Haiku 5.5, v2 prompt, status `answered`, cites `L04_p12` and `L04_p13`)

> The passages describe Laplace (add-one) smoothing. Before smoothing, a word never seen in training has a count of zero, which gives it a zero probability and can break the classifier. To fix this, add 1 to every word-count numerator, and add V (the vocabulary size) to the denominator. An unseen word then gets a positive numerator and therefore a nonzero probability. The effect is that some probability mass moves from previously seen words to unseen ones. The lecture illustrates this with an add-one example; it does not state a general validated estimator beyond that adjustment.

**Relevant supplied evidence** from *04 - Statistical Task Classification.pdf*

- **Page 12, `L04_p12`.** Naive Bayes assumes conditional word independence. An unseen word can have zero probability. The slide proposes smoothing and explains that argmax can still classify correctly when probability estimates are miscalibrated.
- **Page 13, `L04_p13`.** The slide’s add-one example adds 1 to the numerator and vocabulary size to the denominator. The adjustment gives unseen words nonzero probability and transfers some probability mass from seen words.
- **Page 8, `L04_p08`.** The supplied passage describes the class-conditional document likelihood as a joint probability over the word sequence. The response cites pages 12 and 13.

**Disputed claim.** A zero probability “can break the classifier.”

**Accepted judgment.** Factual support and claim-level citation support fail. “Can break the classifier” adds an unspecified consequence beyond the zero-probability problem and add-one adjustment in the cited passages. Page 8 provides context for a narrower zero-class-likelihood claim, which the answer neither states nor cites.
