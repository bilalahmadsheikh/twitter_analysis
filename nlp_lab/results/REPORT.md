# NLP Lab – University Student Feedback Intelligence System
## Final analytical report

*Pipeline: BERT (`nlptown/bert-base-multilingual-uncased-sentiment`, 5 stars → 3 classes) + GPT-2 (`gpt2`) + rule-based response verification, run end-to-end on a T4 GPU in `nlp_student_feedback_intelligence_executed.ipynb`. All numbers below come from that executed notebook.*

## 1. Dataset (Task 1)
* Raw file: **149** records (`student_feedback_raw.csv`) containing deliberate duplicates, missing values and noisy text (HTML, URLs, e-mail addresses, repeated punctuation, inconsistent label casing).
* Cleaning: dropped **3** records without text, **2** without a label and **10** duplicates (case/punctuation/whitespace-insensitive); stripped HTML/URLs/e-mails, collapsed repeated punctuation and whitespace.
* Final: **134** cleaned records (`student_feedback_clean.csv`) → **107** train / **27** test (stratified 80/20).
* Classes: Positive 48, Negative 48, Neutral 38. Topics: teaching quality 30, laboratory facilities 29, course content 27, faculty performance 24, learning environment 24.

## 2. BERT sentiment classification (Task 2)
* The pre-trained model (no training on our data) reaches **87.3 % accuracy on all 134 records** and **85.2 % on the 27-record test split**. Each prediction has a confidence score (`bert_predictions_test.csv`). The confidence is the probability of the winning *star* rating, not a calibrated 3-class probability.
* Mean confidence is **0.58 when correct vs 0.44 when wrong**, so low confidence is a useful warning sign.
* Confusion matrix, all records (rows = actual):

| actual \ predicted | Positive | Negative | Neutral |
|---|---|---|---|
| Positive | 48 | 0 | 0 |
| Negative | 2 | 42 | 4 |
| Neutral | 5 | 6 | 27 |

* All 17 errors are Neutral or Negative comments: **no Positive comment was misclassified**. 11 of the 17 errors are Neutral comments (e.g. "neither good nor bad", "okay, nothing special") pushed to Positive or Negative, because a 5-star model has no real notion of "neutral".
* **Extension – fine-tuning:** `bert-base-uncased` fine-tuned on the 107 training comments reaches **92.6 % test accuracy (macro-F1 0.914)** versus **85.2 % (macro-F1 0.838)** for the pre-trained star model on the same 27 test comments. With only 27 test records this is one or two comments' difference, so it is indicative rather than conclusive.

## 3. GPT-2 experiments (Task 3)
Full outputs: `gpt2_experiments.csv` (inside the executed notebook).
* **Temperature** (5 samples each, top-k off). Diversity = share of unique word bigrams:

| temperature | distinct-bigram ratio | avg. words |
|---|---|---|
| 0.2 | 0.583 | 40.8 |
| 0.7 | 0.948 | 39.6 |
| 1.0 | 0.964 | 40.4 |
| 1.5 | 1.000 | 35.4 |

  At 0.2 the samples repeat each other; 0.7–1.0 are varied but already drift off-topic ("…because of their protagonist, Steve Rider…" at T=1.0); at 1.5 the text is word salad.
* **max_new_tokens** (20 / 50 / 100): short limits stop mid-sentence; at 100 tokens the text drifts into an invented news story ("…said Ravi Prasad, head of the Centre for Indian…").
* **Decoding strategy:** greedy repeats itself ("we have to be very careful…" twice); beam search (4 beams, no repeated 2-grams) is fluent but generic; pure sampling is the most erratic ("a concurrent merger in 2017 and 2018"); top-k / top-p sampling are more coherent than pure sampling.
* **Prompts:** starting a sentence ("…because", "…should improve") yields on-topic openings, but GPT-2 still invents people, institutions and facts ("Prof. Elisha Jain, assistant professor at the University of Illinois", "Dr. K.S. Srinivasan", "National Institutes of Health"). The instruction-style prompt ("Write a polite reply to this student complaint…") is **ignored** – GPT-2 simply continues the text. This is why the hybrid system uses a few-shot prompt.

## 4. GPT vs BERT (Task 4)
Same 27 test feedbacks for every model (GPT-2 classifies with a 6-shot prompt by scoring the next token Positive/Negative/Neutral):

| model | accuracy | macro F1 |
|---|---|---|
| BERT (pre-trained, stars) | 0.852 | 0.838 |
| BERT (fine-tuned) | 0.926 | 0.914 |
| GPT-2 (6-shot prompt) | 0.259 | 0.137 |

GPT-2 answered "Neutral" for **all 27** comments (it follows the label of the last example in its prompt), i.e. it did not really classify at all.

1. **Better for classification: BERT.** An encoder trained to map a sentence to a label; the GPT-2 prompt baseline is at chance level.
2. **Better for generation: GPT-2.** A decoder trained for next-token prediction. BERT cannot write new text; its masked-LM head only fills gaps.
3. **Why bidirectional attention in BERT?** Its task is to *understand* a complete sentence, so each token sees left **and** right context (masked-language-modelling). Negation and contrast ("not good", "good but crowded") need the whole sentence. In the fill-mask demo, BERT predicts "book/text" for "The [MASK] explains concepts very clearly" and "no/limited" for "The lab has [MASK] equipment, so students cannot finish practicals" – the words *after* the gap change the prediction.
4. **Why causal attention in GPT?** It must predict the next token without seeing it; tokens may only attend to earlier tokens, which matches left-to-right generation and allows caching.
5. **Can GPT generate incorrect or irrelevant information? Yes – in our run it did so constantly.** When given real feedback as a prefix, none of the six continuations was a faithful continuation of the feedback, and most were unrelated: "The lab needs better equipment" became "…to detect and treat Ebola…", "The faculty members are very supportive…" became "For more information, call (951) 735-3200.", and "The course is average" turned into a description of a computer-science curriculum. It invents people, institutions, phone numbers and facts, ignores instructions and has no notion of truth.

## 5. Performance evaluation (Task 5)
Pre-trained BERT on all 134 records: accuracy **0.873**, macro precision **0.873**, macro recall **0.862**, macro F1 **0.863**.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Positive | 0.873 | 1.000 | 0.932 | 48 |
| Negative | 0.875 | 0.875 | 0.875 | 48 |
| Neutral | 0.871 | 0.711 | 0.783 | 38 |

Test split (27): accuracy 0.852, macro F1 0.838 (Positive 1.00 / Negative 0.80 / Neutral 0.71 F1). Confusion-matrix heat-maps: `confusion_matrices.png`.

**Why accuracy alone is not sufficient.** Accuracy hides *which* errors occur and is inflated by the majority class. On an imbalanced stream (48 Positive, 4 Negative, 2 Neutral) a model that always answers "Positive" scores **accuracy 0.889** but **macro-F1 0.314** and **recall 0 for Negative**: it never finds a single complaint, which is exactly what the university needs to find. (On that same stream BERT happens to score 1.00 because it classified all 54 records correctly.) Precision tells us how trustworthy a predicted label is, recall how many real cases we catch, F1 balances them, and the confusion matrix shows *where* the model fails – here almost entirely on the Neutral class (recall 0.71).

## 6. Important words and phrases
* Most frequent words (after stop-word removal; negations kept): **lab (19), very (16), teaching (15), not (13), course (12), laboratory (10), computers (9), lectures (8), environment (8), instructor (7), faculty (7), classes (7)**.
* Most frequent phrases: **learning environment (5), course content (4), does not (4), teaching quality (4), teaching assistants (3), lab computers (3), air conditioning (2), lab facilities (2), explains very (2)**.
* Terms most distinctive for each sentiment (smoothed log-odds, `important_terms.png`):
  * **Positive:** *great, excellent, really, modern, useful, encourages, explains very, sessions, real, up to date*.
  * **Negative:** *cannot, does not, poor, outdated, needs, confusing, badly, air (conditioning), enough, materials*.
  * **Neutral:** *okay, neither … nor, acceptable, fine, average, bad (as in "neither good nor bad"), reasonable, "helpful not" (mixed comments)*.
* Interpretation: complaints concentrate on **laboratory facilities** (14 of 29 lab comments are negative – the most of any topic): outdated or slow equipment, too few computers, air conditioning and connectivity; plus unclear teaching ("does not explain", "confusing"). Praise concentrates on **teaching quality** (14 of 30 positive): clear explanations, modern methods, useful practicals. Neutral comments are dominated by hedge words (*okay, fine, average, acceptable, neither/nor*).

## 7. Dashboard (Task 6)
`dashboard.png`: total **134** records; BERT-predicted sentiment **Positive 41.0 %, Negative 35.8 %, Neutral 23.1 %** (actual labels 35.8 / 35.8 / 28.4 %); distribution chart (predicted vs actual), feedback by topic, and sample GPT-generated text. BERT over-predicts Positive and under-predicts Neutral, as expected from the confusion matrix.

## 8. Hybrid GPT + BERT system and response verification (Task 7)
**Workflow implemented:** feedback → BERT label + confidence → Python confidence band (low < 0.40 → flag for human review) → GPT-2 prompt containing the feedback **and** its predicted sentiment (few-shot, because GPT-2 does not follow instructions) → 6 sampled candidates → automatic checklist → first passing candidate, otherwise a safe topic-aware template → sentiment and response displayed together.

**Checklist (rule-based):** no invented policies/numbers · no claimed actions · relevant to the feedback · matches the sentiment · worded as a suggestion, not a commitment · (format).

**Results on the 27 test comments + the lab-sheet example (28 inputs, 168 raw GPT-2 candidates):**
* Only **16.7 %** of raw GPT-2 candidates passed every check.
* Raw failure rate per check: invented policy **0 %**, claimed action **0 %**, relevance **41.7 %**, sentiment match **73.2 %**, suggestion wording **36.3 %**, format **1.2 %**.
* So the few-shot prompt successfully suppressed invented policies and claimed actions, but GPT-2 mostly failed on *relevance and tone*: it copied the example topics from the prompt (the lab-internet example), repeated the student's own sentence, produced non-suggestions ("The lecturer cannot understand…") or wrote about something else entirely. These failures are listed in `gpt2_failure_log.csv` (in the notebook output).
* The **fallback template** was needed for **16 of 28** inputs; 12 inputs received an accepted GPT-2 response; 1 input was flagged for human review. 27 of 28 (96 %) of the final responses pass the full checklist (the notebook does not record which single response failed; the printed first 10 all passed). Note that 16 of the 28 final responses are generic templates, not GPT-2 text.

**Verified sample responses (from the run):**

| Feedback | BERT | Response | Source |
|---|---|---|---|
| The lab needs better equipment | Negative (0.41) | "The university should look into the equipment used for the lab." | GPT-2 |
| The faculty members are very supportive and always available during office hours. | Positive (0.53) | "Thank you for this encouraging feedback. The department could share it with the staff involved in faculty performance and consider continuing the practices that students value." | fallback |
| The staff are fine, I have no strong opinion about them. | Neutral (0.62) | "Thank you for the feedback. The department could gather more specific comments about faculty performance to understand what would make the experience better for students." | fallback |

**Honest assessment of the verification layer.** The checklist is heuristic (regex + word lists) and **too lenient on relevance**: a few accepted GPT-2 responses are formally valid but weak, e.g. for the lab-sheet example ("outdated computers… cannot complete practical assignments") GPT-2 produced *"The university should find a new lab online that will support their lab's student work."*, and for "There are not enough computers in the lab" it produced *"…consider making the lab internet available at no cost to students"* (copied from a few-shot example). Both pass the automatic checks but would not be sent without human review. Recommended hardening: require word overlap with the feedback itself (not just the topic), reject near-copies of the few-shot examples, use more candidates, and keep a human in the loop.

## 9. Conclusions and limitations
* BERT is the right tool for classification, GPT-2 for generation; combining them works only with guard-rails around the generator, and even then GPT-2 (124 M parameters, not instruction-tuned) produces mostly fallback text. An instruction-tuned LLM would follow the response brief far better but still needs the same verification layer.
* The 5-star model's weakness is the Neutral class; fine-tuning on in-domain labels (extension) improved test accuracy from 85 % to 93 %.
* The dataset is small (134 synthetic, hand-written comments, one labeller) and the test set has only 27 records: results are indicative, not statistically strong.

## Files
`nlp_student_feedback_intelligence_executed.ipynb` · `student_feedback_raw.csv`, `student_feedback_clean.csv`, `train.csv`, `test.csv` · `bert_predictions_test.csv`, `hybrid_responses_first10_from_run.csv` · `confusion_matrices.png`, `important_terms.png`, `dashboard.png` · `REPORT.md` / `REPORT.docx`.
