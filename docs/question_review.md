# Development question review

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
