"""Analysis markdown for Part A, keyed by the cell tag used in assemble.py.
Numbers are copied from the executed Kaggle run (2xT4, Qwen2.5-7B-Instruct fp16, greedy decoding)."""

ANALYSIS_A = {}

ANALYSIS_A["T1_ANALYSIS"] = """### What the answers show

All five answers are labelled **unsupported**: none of them contains the correct value from the documents. Instead of a number, the model answers with a generic opening ("To provide you with accurate information ... I would need to refer to the specific policy", "The specific CGPA requirement ... can vary") and then describes what such policies usually contain. This model is polite about it; a model that is less careful will often fill the gap with a confident, plausible number, and in a short answer the reader cannot tell the two apart.

**Why can't a pretrained LLM answer questions about a private document?**

1. *It never saw the document.* The model's knowledge is whatever was in its training data. A university policy that is private, new or invented ("Meridian State University" does not exist) is simply not in its weights, and the weights cannot be edited by pasting a PDF next to the question.
2. *Facts that vary between institutions cannot be guessed.* "Minimum attendance" is 75% here, 80% or 85% elsewhere. A model can only give the typical value, which is wrong for this institution.
3. *It has no way to say where an answer comes from.* Even when it is right, there is no document and page behind the statement.
4. *Knowledge goes stale.* Policies change every year; the training data stops at a fixed date.

Retrieval-augmented generation addresses all four: the relevant text is **retrieved from the user's own files at question time and put in the prompt**, so the model reads the facts instead of recalling them, and the page it read can be cited. The rest of this notebook builds that pipeline."""

ANALYSIS_A["T3_ANALYSIS"] = """### Does a larger chunk size always improve quality?

**No.** On the five questions of the task, all three indexes answer every question correctly, so answer accuracy cannot separate them (a ceiling effect: the questions are single-fact questions). What does change is the price paid for the same answer:

| experiment | chunk size / overlap | chunks in index | page precision @3 | prompt length (chars) | generation time |
|---|---|---|---|---|---|
| A | 200 / 0 | 134 | **0.80** | 714 | 1.8 s |
| B | 500 / 50 | 63 | 0.47 | 1554 | 2.2 s |
| C | 1000 / 100 | 40 | 0.33 | 2953 | 2.6 s |

Bigger chunks put more unrelated text in front of the model: precision falls from 0.80 to 0.33, the prompt is four times longer, and generation is slower. Smaller chunks give a precise context, but the supplementary check on all ten evidence questions shows their limit: the fact hit rate at k = 3 is 0.8 for **every** configuration, and the two questions that fail (Q7 and Q8) fail for all three. Those questions need two separate passages from different documents; neither a bigger nor a smaller chunk puts both into the top three.

**Sensitivity of the conclusion.** The comparison uses five questions in which every configuration already succeeds, so it says "bigger chunks are not needed for these questions", not "small chunks are always better". A sentence that is split across a 200-character boundary is the risk of small chunks (the facts in this corpus are short, which favours them), and Part B repeats the comparison at k = 3, 5 and 8 on retrieval only before deciding on the configuration to use."""

ANALYSIS_A["T4_ANALYSIS"] = """### Can retrieving more chunks reduce answer quality?

**Yes in principle; in this corpus it shows up as dilution and cost, and as one clear failure on an ambiguous question.** The k sweep over all twelve questions (configuration C) gives:

| k | answer accuracy | fact coverage | page precision | prompt length (chars) | generation time |
|---|---|---|---|---|---|
| 1 | 0.75 | 0.70 | 0.70 | 537 | 2.1 s |
| 3 | 0.83 | 0.85 | 0.50 | 1561 | 2.8 s |
| 5 | 0.83 | 0.90 | 0.36 | 2555 | 3.2 s |
| 10 | 0.83 | 0.95 | 0.25 | 4995 | 4.0 s |
| 20 | 0.83 | 1.00 | 0.15 | 9698 | 6.1 s |

* **Too few chunks hurt:** with k = 1 one more question (Q3) is lost because the single chunk does not hold the fact.
* **More chunks stop helping early.** Accuracy is flat at 0.83 from k = 3 to k = 20, while the prompt grows about six-fold, precision falls from 0.50 to 0.15, and generation time triples. No question that was answered correctly at a small k became wrong at a larger k in this run.
* **Coverage is not comprehension.** At k = 20 every needed fact is in the context (coverage 1.00), yet Q7 and Q8 are still wrong at every k. Those answers fail because the model does not combine the two facts correctly, not because retrieval missed them.

**The ambiguity probes** (questions that collide with near-duplicate facts in the documents) show the harm more clearly:

* P1 (minimum attendance) and P3 (credit hours) are answered with the right value, and without any of the distractor values, for every k >= 3.
* **P2 ("What CGPA do I need?")** is ambiguous: 2.00 to graduate, 3.00 for a merit scholarship, 3.50 for honours, and so on. With k = 1, 3 and 5 the answer does not contain the graduation value at all and lists scholarship and honours requirements instead; with k = 10 and 20 the right value finally appears, but inside a list of the other CGPA requirements. At no k is the answer focused on the one value that was meant.

So more context can bring the right fact into view, and at the same time bring in the competing facts that blur the answer. The practical rule is to pick the smallest k that reaches the needed evidence (k = 3 to 5 here) and to resolve genuinely ambiguous questions by asking the user to clarify, which retrieval alone cannot do."""

ANALYSIS_A["CLOSING"] = """---
## Summary of Part A

* The standalone model gave no correct answer to the five questions about the private documents (Task 1).
* A multi-PDF pipeline keeps the document name and page number for every chunk (Task 2).
* Chunk size has little effect on answer accuracy for single-fact questions, but larger chunks cost precision, prompt length and time (Task 3).
* `k` is a parameter of retrieval; more chunks raise coverage but not accuracy beyond k = 3, and ambiguous questions get blurred answers (Task 4).

Part B continues with hallucination control, source citation, the evaluation and the prompt-injection experiment.

*Bilal Ahmad - Reg. No. 2023162*"""
