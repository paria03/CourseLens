# Question and QA case review

Each question was checked against its original PDF page and the audited passage.
The evidence below describes what a student can answer from the gold passage.
Alternatives are other slides that can support the answer. Related slides give
only part of the answer or use a different example. The primary metric still
uses the exact gold chunk ID. Retrieval rankings were excluded from label and
wording decisions.

All 30 audited questions are answerable from their gold passages. Three
paraphrased prompts were clarified. All 30 gold IDs, source pages, and wording
types stayed the same. There are 15 direct and 15 paraphrased questions.

| ID | Type | Gold chunk | Evidence in the gold passage | Alternatives and related slides |
|---|---|---|---|---|
| Q01 | Direct | `L03_p05` | Defines a language model as an assignment of probability to a word sequence. | `L03_p55` repeats the definition. |
| Q02 | Paraphrased | `L03_p05` | Explains that fluent word sequences receive higher probability than word salad. | `L03_p55` also connects a good model with grammatical, fluent sequences. `L03_p04` frames the problem. |
| Q03 | Paraphrased | `L03_p10` | Presents a scrambled and fluent sentence with the same unigram score. The equal scores show what individual word counts miss. | `L03_p11` explains why a model sensitive to order is needed. |
| Q04 | Direct | `L03_p15` | States that the next token depends only on the last k tokens and shows the history size for each example. | `L03_p28` describes the small n-gram window in its training example. |
| Q05 | Paraphrased | `L03_p15` | A shorter history is a tractable approximation and can miss long-distance dependencies. | `L03_p14` motivates using approximate history. |
| Q06 | Paraphrased | `L03_p24` | Uses a spam example to show how class-specific word probabilities give the probability of a class given a word. | `L04_p09` and `L04_p10` extend that approach to documents and multiple tokens. |
| Q07 | Paraphrased | `L03_p28` | The slide explicitly calls “I like rain” a plausible unseen pattern and says an unseen event can have zero probability. | `L03_p29` shows that the unseen “like rain” bigram has probability zero and illustrates the effect on perplexity. |
| Q08 | Direct | `L03_p29` | Defines perplexity and gives the inverse sequence probability to the power 1/N, as well as the bigram form. The equations were missing from the old extraction. | `L03_p30` explains the intuition without the definition as an equation. |
| Q09 | Direct | `L03_p30` | Equates perplexity 10 with ten equally likely next-word choices and explains why lower perplexity is better on the test set. | `L03_p55` supports the lower-is-better portion. |
| Q10 | Direct | `L03_p32` | Gives the add-one rule and the vocabulary-size adjustment in the denominator. The restored formula makes both operations explicit. | `L03_p34` shows the same formula in an exercise. `L03_p35` gives worked results. |
| Q11 | Direct | `L03_p36` | Explains that a large vocabulary term in the denominator takes too much mass from observed n-grams, especially after rare histories. | `L03_p54` summarizes the large-vocabulary weakness. |
| Q12 | Direct | `L03_p39` | Describes training with different k values, choosing using validation data, and measuring final performance on test data. | `L03_p37` identifies k as a hyperparameter without explaining selection. |
| Q13 | Paraphrased | `L03_p41` | Replaces out-of-vocabulary tokens with `<UNK>` at test time and prepares that token by replacing rare types during training. | `L03_p40` distinguishes an unseen pair from a word outside the vocabulary. |
| Q14 | Direct | `L03_p42` | Contrasts falling back after an unseen n-gram with always blending multiple model orders using weights. | `L03_p43` gives a variant of backoff and `L03_p49` shows an interpolation example. |
| Q15 | Paraphrased | `L03_p50` | “I” is common overall but seldom follows “with”. The “San Francisco” example makes the same point about context. The answer does not rely on the chart's disputed counts. | `L03_p51` compares the diversity of “chair” and “Francisco” contexts. |
| Q16 | Direct | `L04_p08` | Names the conditional independence assumption and gives “prize” and “win” as a counterexample. | `L04_p10` states the token assumption and `L04_p12` explains its consequences. |
| Q17 | Direct | `L04_p10` | Says to discard word order and multiply token likelihoods given the class. | `L04_p08` names the unigram assumption without explaining how the token scores are combined. |
| Q18 | Paraphrased | `L04_p10` | Explicitly says that order is discarded in the lecture's bag-of-words model. The claim is about that representation. | `L04_p25` and `L04_p26` show the limitation for negation and multi-word expressions. |
| Q19 | Paraphrased | `L04_p12` | Explains that argmax can identify the highest-scoring class even with miscalibrated probabilities. | `L04_p10` gives the decision equation. |
| Q20 | Direct | `L04_p13` | Adding one gives unseen words a positive numerator. Adding V adjusts the denominator. This supports the conceptual question without assuming the slide's questionable notation is a general estimator. | `L04_p12` introduces the zero-count problem. `L03_p32` gives the analogous language-model rule. |
| Q21 | Paraphrased | `L04_p15` | A distinctive word is frequent in one part and uncommon elsewhere. The sports example explains why the domain matters and a generic stopword list is insufficient. | `L04_p21` shows how corpus-wide frequency changes TF-IDF. |
| Q22 | Paraphrased | `L04_p18` | Gives basic IDF as log(N/n_t). “In” and “the” occur in all three documents, so the ratio is one and the logarithm is zero. | `L04_p19` supplies the log interpretation and `L04_p21` shows the zero result. `L04_p22` uses a different, smoothed formula. |
| Q23 | Direct | `L04_p23` | Describes building corpus TF-IDF vectors, transforming the search text, and selecting the highest cosine similarity. | `L04_p16` defines the weights and `L04_p20` illustrates them. |
| Q24 | Paraphrased | `L04_p26` | The “solid” and “not solid” examples show why treating the words independently can down-weight the negation. | `L04_p25` identifies the failure mode without explaining the example. |
| Q25 | Direct | `L04_p27` | Contrasts modeling document likelihood and class prior with modeling the class posterior directly. | `L04_p42` summarizes both models. |
| Q26 | Paraphrased | `L04_p27` | Identifies logistic regression as discriminative and explains that it learns to tell classes apart without modeling document generation. | `L04_p42` identifies logistic regression and its direct class probability. |
| Q27 | Direct | `L04_p35` | The columns distinguish absolute and squared weight constraints. The figure contrasts a diamond and a circle, and the slide explains which constraint can set weights to zero. | `L04_p34` motivates regularisation without distinguishing L1 and L2. |
| Q28 | Paraphrased | `L04_p38` | Compares two 90%-accuracy examples and explains the importance of a baseline and class imbalance. | `L04_p42` qualifies accuracy by class balance. |
| Q29 | Paraphrased | `L04_p40` | Treats spam as positive. Legitimate mail flagged as spam is a false positive and lowers precision. Missed spam lowers recall. | `L04_p39` defines false positives and false negatives in a review example. |
| Q30 | Direct | `L04_p41` | Defines the harmonic mean of precision and recall and explains its sensitivity to the lower value. The equation and heatmap support the explanation. | `L04_p40` defines the component metrics. |

## Wording changes

- **Q05** used “previous one or two words” as if that were the limit for every
  n-gram. “Just a few previous words” asks about the tractability trade-off
  without fixing the history size.
- **Q06** could be read as asking whether an unchanged next-word predictor
  classifies spam directly. The revised prompt asks whether estimating word
  probabilities can also help with spam classification, as the slide demonstrates.
- **Q07** now describes a model using only patterns observed in training. This
  limits the zero-probability question to the count-based example on the slide.

Q18 concerns the lecture's bag-of-words representation, Q22 explicitly asks
about basic IDF, and Q29 uses spam as the positive class on its source slide.
Those scope details were recorded here while retaining the original prompts.

## Held-out retrieval candidates (Issue #5)

**Teammate review is pending.** The 20 questions in
[`data/questions_heldout.csv`](../data/questions_heldout.csv) are candidates
for the held-out freeze. Each lecture contributes five direct and five
paraphrased questions.

Each primary chunk contains enough text to answer its question on its own.
The labels were chosen from the frozen text and verified against the matching
one-based PDF pages. The two PDFs match the Issue #4 fingerprints in the
[data manifest](data_manifest.json). An alternative is marked when another
slide supports the question or a stated part of it. These notes inform error
analysis. Primary retrieval scoring uses the exact `correct_chunk_id`.

| ID | Type | Gold and PDF page | Evidence in the gold passage | Alternative or related evidence |
|---|---|---|---|---|
| H01 | Direct | `L03_p09` (p. 9) | The unigram table counts two instances of “like” among nine tokens and gives 2/9. | `L03_p08` gives 2/9 and the toy corpus. Page 9 shows the unigram calculation explicitly. |
| H02 | Direct | `L03_p17` (p. 17) | The denominator is the count of the preceding two words together. | `L03_p16` explains relative frequency in the bigram case. |
| H03 | Direct | `L03_p25` (p. 25) | The diagram labels `P(b given a)` as likelihood and `P(a given b)` as posterior. | `L04_p09` applies the equation to documents and labels the likelihood. |
| H04 | Direct | `L03_p46` (p. 46) | For a count of 1, three categories occurred once and one occurred twice. The adjusted count is `(1 + 1) × 1 / 3 = 2/3`. | `L03_p48` repeats the Good-Turing formula with different data. `L03_p45` introduces the categories and counts. |
| H05 | Direct | `L03_p52` (p. 52) | The `max` operation floors the discounted count at zero. The continuation probability divides the number of distinct observed bigrams ending in the target word by the total number of distinct observed bigrams. | Partial support: the frozen `L03_p49` passage adds a cross-reference to the zero floor on page 52. The original page 49 shows interpolated absolute discounting with an ordinary unigram probability. `L03_p51` gives the continuation probability. Together these two frozen passages cover both parts. |
| H06 | Paraphrased | `L03_p14` (p. 14) | Multiply the first word's probability, the second given the first, and the third given the first two. | `L03_p12` gives the same three-event factorization in general notation. |
| H07 | Paraphrased | `L03_p22` (p. 22) | Generation stops when the model emits `</s>`. | `L03_p16` defines the end marker in the training corpus. |
| H08 | Paraphrased | `L03_p31` (p. 31) | Smoothing reallocates probability from observed word pairs to unseen pairs. | `L03_p36` describes the transfer for Laplace smoothing. |
| H09 | Paraphrased | `L03_p30` (p. 30) | The slide explicitly says low perplexity on held-out text gives no guarantee of good performance on other NLP tasks. | `L03_p55` discusses perplexity for comparing language models and limits its examples to that use. |
| H10 | Paraphrased | `L03_p43` (p. 43) | The pruning section recommends removing low-frequency words or n-grams. | |
| H11 | Direct | `L04_p09` (p. 9) | `P(document)` is shared by all classes for the same document, so it leaves the class ranking unchanged. | `L04_p10` shows the resulting class choice using only the numerator. |
| H12 | Direct | `L04_p22` (p. 22) | The Boolean variant assigns 1 whenever the term is present, regardless of how often it appears. | `L04_p17` works out normalized term frequency, a different variant. |
| H13 | Direct | `L04_p28` (p. 28) | The feature weight's sign determines whether the output increases or decreases as the input feature increases. | `L04_p29` applies the sigmoid to several weighted features. |
| H14 | Direct | `L04_p31` (p. 31) | In the annotated equation, label 0 selects `log(1 - p)` inside the negative mean. The original worked table appears to swap its two log-column headings. For `p = 0.3140`, the entry under `log(p)` is `-0.3769`, approximately `log(1 - p)`. Use the annotated equation for the label. | Complete alternative: substituting label 0 into the formula in `L04_p30` gives the same term. |
| H15 | Direct | `L04_p33` (p. 33) | The pseudocode stops when either the parameter-update norm or the gradient norm falls below the threshold. | |
| H16 | Paraphrased | `L04_p05` (p. 5) | Sorting into several topics uses more than two possible labels. The junk-mail example has two. | `L04_p03` illustrates the two email labels. |
| H17 | Paraphrased | `L04_p11` (p. 11) | The class prior is 1/3 because one of the three example reviews is positive. | `L04_p06` and `L04_p07` show the three labeled reviews, from which the same fraction can be counted. |
| H18 | Paraphrased | `L04_p17` (p. 17) | “Gardens” occurs once in each of those two documents. Dividing by document length gives 1/7 in the first and 1/5 in the third. | Complete alternative by calculation: `L04_p16` supplies the term-frequency formula and the example documents. The original PDF page 20 shows the rounded `gardens` term frequencies (0.143 and 0.200). The frozen `L04_p20` passage omits that row. |
| H19 | Paraphrased | `L04_p29` (p. 29) | The slide uses `>= 0.5` for class 1 and labels the positive review 1. | `L04_p28` shows the probability curve and its midpoint. |
| H20 | Paraphrased | `L04_p39` (p. 39) | The actual-negative row and predicted-positive column intersect at 2 false positives. | `L04_p40` uses false positives for a spam example. |

The labels use these source-specific interpretations.

- H02 asks for the denominator of a count estimate. Q04 asks how much
  history the Markov assumption retains. H06 asks for the full-history
  factors before any approximation.
- H04 distinguishes the adjusted count from the resulting probability and
  the mass reserved for unseen categories. H05 asks about the zero floor
  and the continuation probability in the Kneser-Ney equation.
- H08 asks where probability mass comes from. Q10 and Q11 ask about the
  add-one calculation and its large-vocabulary behavior. H09 asks about
  transfer to other tasks. Q08 and Q09 ask about the definition and
  interpretation of perplexity.
- H11 asks why the denominator can be ignored for a fixed document.
  H12 and H18 address Boolean and length-normalized term frequency,
  respectively. Q22 addresses basic inverse document frequency.
- H19 uses the worked classifier's tie rule. H20 reads a specific table
  cell. Q29 asks which metric is affected by a different classifier's
  false alarms.

## QA case candidates (Issue #5)

**Teammate review is pending.** The 11 cases in
[`data/qa_cases.csv`](../data/qa_cases.csv) test whether the supplied evidence
supports an answer and whether the citations point to that evidence.
QA10 and QA11 deliberately use the same question with different passages
to test whether context resolves the ambiguous wording.

| Case | Supplied evidence and reason for the expected outcome |
|---|---|
| QA01 | `L03_p35` gives both worked probabilities. `L03_p33` is the earlier exercise and lacks the smoothed value. This tests exact worked values and citation of the result. |
| QA02 | `L04_p39` gives 7 true positives and 13 false negatives. `L04_p40` gives the recall formula. `L04_p41` is a related F1 slide. An answer needs both the calculation and its source counts. |
| QA03 | `L03_p43` identifies 0.4 as the example discount and says the score is a relative frequency. `L03_p42` covers ordinary backoff and could attract an incorrect citation. |
| QA04 | `L03_p30` and `L03_p55` cover perplexity. The illustrative 10 is easy to mistake for a reported value. The corpus gives no GPT-2 result on WikiText-103. |
| QA05 | `L04_p14` supplies a spam exercise and `L04_p26` describes Naive Bayes as fast. The corpus gives no elapsed training time for the exercise. |
| QA06 | Supply an empty passage list. The closest corpus evidence, `L04_p39`, is a confusion matrix at one operating point. The corpus gives no reported ROC-AUC. |
| QA07 | `L03_p33` and `L03_p34` supply the counts and a Laplace exercise. The distinct add-k exercise in withheld `L03_p37` specifies `k = 0.1`. |
| QA08 | `L04_p34` and `L04_p42` name L1 and L2. Only the withheld diagram in `L04_p35` assigns the circle to L2. This tests whether outside familiarity is substituted for evidence. |
| QA09 | `L04_p16` defines TF-IDF and `L04_p27` contrasts the two models. Withheld `L04_p36` explicitly pairs raw counts with Naive Bayes and TF-IDF with logistic regression. |
| QA10 | `L04_p06` resolves the meaning as favorable review sentiment, labeled 1. `L04_p28` adds no alternative meaning for the label. |
| QA11 | `L04_p39` concerns positive reviews and `L04_p40` uses spam as positive. Either is plausible with the bare question. The expected response states that the intended task is unclear and returns empty sources under the existing QA contract. |
