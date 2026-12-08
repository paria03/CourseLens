# CourseLens demo cases

For retrieval, use the questions as written and show up to three passages.
The rankings below are verified against the frozen `issue-27-v1` corpus and the saved
`issue-15-dev` and `issue-15-heldout` runs. The expected source is the primary
gold slide. The evidence column describes what to point out in the passage.
[Development questions](../data/questions.csv) · [Held-out questions](../data/questions_heldout.csv) ·
[Saved rankings by method](../results/issue-15-comparison.md#reproducing-the-runs)

| Source | PDF |
| --- | --- |
| Lecture 3 (`L03`) | `03 - Language Models.pdf` |
| Lecture 4 (`L04`) | `04 - Statistical Task Classification.pdf` |

## Successful retrievals

| Case | Exact demo question | Expected source and evidence | Saved result |
| --- | --- | --- | --- |
| Q27 · Development · Direct | What is the difference between L1 and L2 regularisation in logistic regression? | Lecture 4 p. 35 (`L04_p35`). Show the absolute-weight and squared-weight constraints, plus the diamond and circle in the slide description. | Rank 1 for TF-IDF, GloVe and MiniLM. Rank 2 for keyword, behind the overfitting slide. |
| Q24 · Development · Paraphrased | Why does Naive Bayes have trouble with negative reviews that use words like "not"? | Lecture 4 p. 26 (`L04_p26`). Show how “solid” and “not solid” get different labels, and why treating the words independently can down-weight negation. | MiniLM rank 1, GloVe rank 3. Keyword and TF-IDF miss the gold slide in the top three. |
| H07 · Held-out · Paraphrased | When a model is making up a sentence one word at a time, what tells it to stop? | Lecture 3 p. 22 (`L03_p22`). Generation stops when the model emits `</s>`. | TF-IDF and GloVe rank 1. Keyword and MiniLM miss the gold slide in the top three. |
| H17 · Held-out · Paraphrased | Before reading a review from the sample, what chance would I give it of being positive based only on how the three reviews were labeled? | Lecture 4 p. 11 (`L04_p11`). One of three reviews is positive, giving a prior of 1/3. | TF-IDF rank 1, MiniLM rank 2, GloVe rank 3. Keyword misses the gold slide in the top three. |
| H20 · Held-out · Paraphrased | In the example with 500 movie reviews, how many negative reviews got labeled positive? | Lecture 4 p. 39 (`L04_p39`). Read two false positives from the actual-negative row. | Rank 1 for all four methods. |

## Near misses and known failures

| Case | Exact demo question | Expected source and evidence | Saved result |
| --- | --- | --- | --- |
| H14 · Held-out · Direct | Which log term contributes to binary cross-entropy for a training example with label 0? | Lecture 4 p. 31 (`L04_p31`). The annotated formula selects `log(1 - p)` inside the negative mean. Use the formula because the worked table's log-column labels appear reversed. | All four rank p. 30 first. Its formula supports the same answer by substitution. MiniLM ranks the gold slide second and TF-IDF third. Keyword and GloVe miss the gold slide in the top three. |
| H15 · Held-out · Direct | What two convergence checks does the lecture's gradient descent pseudocode use? | Lecture 4 p. 33 (`L04_p33`). Either the norm of the update or the norm of the gradient can drop below epsilon. | Keyword, TF-IDF and MiniLM rank it first. GloVe returns a language-model summary, definition and classifier comparison (`L03_p55`, `L03_p05`, `L04_p27`). |
| H18 · Held-out · Paraphrased | Why does 'gardens' get a higher score for how often it appears in the third sample document if it's used once in both the first and third? | Lecture 4 p. 17 (`L04_p17`). It occurs once in each, so the normalized counts are 1/7 and 1/5. | All four miss the gold slide. Keyword, MiniLM and TF-IDF return p. 20 at ranks 1, 2 and 3, respectively. Its “gardens” row gives the rounded term frequencies. Keyword also finds p. 16, which shows the formula and documents. |
| H19 · Held-out · Paraphrased | If the movie-review classifier gives a review exactly a 50% chance of being positive, which label does it pick? | Lecture 4 p. 29 (`L04_p29`). An output of at least 0.5 predicts class 1. | All four miss the gold slide. MiniLM returns the confusion matrix, accuracy and precision/recall slides (`L04_p39`, `L04_p38`, `L04_p40`), without the tie rule. |

For a short live sequence, use H20 for a reliable result across methods,
H07 for a retriever comparison, and H18 to show how alternate evidence can
still be useful when exact-ID scoring gives a miss. See the
[retrieval report](report_evaluation.md#retrieval-error-analysis) for the
case analysis.

## Fixed-passage QA examples

Show the recorded v2 replies with the supplied passages in the listed order.
These examples bypassed retrieval and come from the prompt-tuning-exposed
set. The restored formula example works well after showing the confusion
matrix in retrieval case H20. [Saved v2 QA responses](../results/qa_review/real_provider/fixed-20261207T071725Z.json)

| Case | Exact question | Supplied passages | Observed outcome and sources |
| --- | --- | --- | --- |
| QA01 · Supported | For 'I rain' in the toy corpus, what probabilities does the worked Laplace example report before and after smoothing? | `L03_p33`, `L03_p35` | Answered 0.0 before and 0.1 after smoothing, citing Lecture 3 p. 35 (`L03_p35`). |
| QA02 · Restored formula | What recall formula does the lecture use, and what value does it give for the 500-review confusion matrix? | `L04_p39`, `L04_p40`, `L04_p41` | Answered **TP/(TP + FN) = 7/(7 + 13) = 35%**. Show the restored formula on Lecture 4 p. 40 and the 7 true positives and 13 false negatives on p. 39. The reply cites both pages. The F1 slide on p. 41 is a distractor. |
| QA04 · Corpus unsupported | What perplexity did the lecture report for GPT-2 on WikiText-103? | `L03_p30`, `L03_p55` | Refused because the passages explain perplexity without reporting a value for that model and dataset. Returned no citations. |
| QA07 · Insufficient context | Which value of k does the lecture use in the add-k exercise that estimates the probability of 'I rain'? | `L03_p33`, `L03_p34` | Distinguished the supplied add-one example from the requested add-k exercise and declined to infer k. Returned no citations. The withheld answer is 0.1 on Lecture 3 p. 37. |
| QA10 / QA11 · Ambiguity | Which outcome is counted as positive? | QA10 uses `L04_p06`, `L04_p28`. QA11 uses `L04_p39`, `L04_p40`. | QA10 answered that the favorable review is class 1 and cited Lecture 4 p. 6. QA11 named both spam and positive movie reviews, declined to choose, and returned no citations. |

The older v1 default-thinking QA11 reply answered the ambiguous question and
failed the refusal criterion. The final review accepted “a message flagged
as spam” as a description of the predicted-positive label.
[QA11 review case](qa_teammate_review.md#1-qa11--what-counts-as-positive)

## Recorded conversation demo

Show the four saved TF-IDF Top-3 turns in order, beginning with the
fresh-session question. The clarification turn stops before QA.
The next three turns have recorded provider answers.
[Reviewed TF-IDF trace](../results/qa_review/real_provider/guidance-20261208T084150Z.json)

| Turn | Input or action | What to show |
| --- | --- | --- |
| Clarification | Ask **Can you explain naive Bayes?** | The app asks for clarification with four topic choices, including **Naive Bayes classification**. No QA answer is attempted. |
| Topic selection | Select **Naive Bayes classification** from the choices and show the grounded answer. | The answer explains conditional word independence, the zero-count problem and the slide's add-one example. Evidence review passed with citations to Lecture 4 pp. 8, 12 and 13. |
| Bounded follow-up | Ask **How is it smoothed?** and show the recorded answer. | The app keeps the Naive Bayes anchor and retrieves fresh passages. Routing passed. Lecture 4 pp. 12–13 support the add-one example. The claim “can break the classifier” failed factual and claim-level citation review. |
| Topic switch | Ask **Why do we use smoothing?** and show the recorded answer. | The app clears the old context and sends the new question on its own. The response cites Lecture 3 p. 55 for smoothing unseen events. It also claims unseen sequences would otherwise get zero probability, which neither eligible passage (pp. 44 and 55) establishes without qualification. Page 31 was below the evidence floor. Show this as a successful reset with a grounding failure. Its release disposition remains open under [Issue #23](https://github.com/paria03/CourseLens/issues/23). |

Two additional probes replayed “How is it smoothed?” after the switch and in a
fresh session. Both used an input-capture stub and excluded the old Naive
Bayes anchor and evidence. They generated no model replies.
[Mocked routing record](../results/qa_review/mocked/guidance-routing.json) ·
[Final QA judgments](report_evaluation.md#teammate-adjudication-and-release-disposition)
