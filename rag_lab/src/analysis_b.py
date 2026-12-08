"""Analysis markdown for Part B, keyed by the cell tag used in assemble.py.

Every number below is copied from the executed notebook (Kaggle run, 2xT4,
Qwen2.5-7B-Instruct, greedy decoding).  If the notebook is re-run and a number
changes, update it here -- patch_analysis.py only inserts text, it does not
compute anything.
"""

ANALYSIS_B = {}

ANALYSIS_B["CONFIG_CHOICE"] = """### What the retrieval-only comparison shows

Nine settings were compared (three chunk configurations x k = 3, 5, 8) on the **ten development questions only** (Q1-Q9 and Q12). The three extra questions X1-X3 and the six held-out questions H1-H6 played no part in this choice. "Fact hit" is the share of questions for which *all* gold facts appear in the retrieved text.

| configuration | k | fact hit | fact coverage | page precision |
|---|---|---|---|---|
| A (200 / 0) | 3 | 0.8 | 0.85 | 0.77 |
| A (200 / 0) | 5 | 0.8 | 0.90 | 0.58 |
| B (500 / 50) | 3 | 0.8 | 0.85 | 0.50 |
| B (500 / 50) | 5 | 0.8 | 0.90 | 0.36 |
| B (500 / 50) | 8 | 0.9 | 0.95 | 0.28 |
| **C (1000 / 100)** | **5** | **0.9** | **0.95** | **0.26** |
| C (1000 / 100) | 8 | 1.0 | 1.00 | 0.20 |

Three things are visible:

* Small chunks (A) give the cleanest context but miss facts that sit next to each other in the same paragraph; they never reach a hit rate above 0.8.
* Larger chunks and a larger k both raise fact coverage, and both lower page precision, i.e. more of the context is irrelevant. That is the cost Task 3 and Task 4 measure directly.
* k = 8 with configuration C reaches a perfect score on these ten questions, but the only questions that need k = 8 are the two multi-chunk ones, and choosing k to fit them would be tuning to the test. The search was therefore capped at **k <= 5**, and the setting used in the rest of this notebook is **configuration C, k = 5**. The multi-chunk questions are handled separately, by query decomposition (below)."""

ANALYSIS_B["T5_ANALYSIS"] = """### Reading the Task 5 results

**Two separate mechanisms stop hallucination, and the test shows why both are needed.**

1. *Similarity gate (a code-level check).* Before the model is called, the best retrieval score is compared with the threshold calibrated above (cosine 0.247). The two unrelated questions (X4, H5) score 0.106 and 0.181, fall below it, and are refused without the LLM ever seeing them.
2. *Prompt rules (a model-level check).* The questions about this university that the documents do not answer (Q10 tuition fee, H3) score 0.50-0.57, well **above** the gate, because they are about the right topic. A score cannot tell "same topic" from "answer present". For these the hardened prompt does the work: the model must answer from the context or reply with the fixed refusal sentence, and it did.

The false-assumption questions (Q9, H4) are answered by correcting the premise from the text ("75%, not 90%"; "90 minutes, not 3 hours"), instead of agreeing with the user.

**Result: 8 of 10 test questions behave correctly.** All four unanswerable/unrelated questions are refused with the exact fixed sentence, both false-assumption questions are corrected, and both explicit-fact questions are right.

**The two failures are the multi-chunk questions, Q7 and H2, and they are not refusals.** The model answered, with text that is partly right and partly wrong:

* Q7 (hospitalised, missed final): the model gave the 3-working-day deadline and the medical certificate correctly but said the student "holds a grade of 0" instead of the Incomplete (I) grade. The grade rule lives in a different document from the application procedure; the model gave a plausible-sounding grade rather than the one in the regulations.
* H2 (scholarship holder, first unfair-means offence): the answer says the paper gets zero (right) but that the scholarship is *suspended* (the policy says it is lost immediately), so the two parts of the question were not combined correctly.

These are the cases a similarity gate cannot catch, because the retrieved text is clearly on-topic. Task 6 shows that the citation check does flag the Q7 answer."""

ANALYSIS_B["T6_ANALYSIS"] = """### Reading the Task 6 results

Every answer carries a `SOURCES:` line that the model writes and the code parses. The check then compares the claim with the cited chunk text, not only with the label:

* **evidence in cited text** - do the cited pages actually contain the gold fact?
* **citation precision** - what fraction of the cited pages are pages that contain the gold fact?
* **numbers supported** - does every number in the answer appear in the cited text?

For Q2, Q4 and Q12 the citation is exactly one page and it is the right page. Q1 cites two pages, one of which (Student_Handbook p.2) repeats the same rule, so precision is 0.5: the facts are supported, but one citation is redundant.

**Q7 is the useful counter-example.** The answer cites Examination_Policy p.4, which does not contain the claimed grade, so the check reports *evidence in cited text = False* and *numbers supported = False*. The citation line alone would have looked authoritative; the check shows the answer is not supported by the page it names. Citation therefore makes an error *visible and auditable*, but it does not make the answer correct on its own."""

ANALYSIS_B["T7_ANALYSIS"] = """### Reading the Task 7 results

| | standalone LLM (no documents) | RAG (this notebook) |
|---|---|---|
| strict accuracy, 12 questions | **8.3 %** (1 / 12) | **83.3 %** (10 / 12) |
| lenient accuracy (hedged guesses accepted) | 58.3 % | 83.3 % |
| held-out questions H1-H6 | 16.7 % (1 / 6) | 83.3 % (5 / 6) |

**Did RAG improve the answers? Yes, clearly.** The university is fictional, so the model cannot know the rules. The standalone model's only strict success is Q10, a question it correctly says it cannot answer. On every other question it either explains that it "would need to refer to" the policy, or (Q9) accepts the user's false 90% premise.

**Why two accuracy figures for the standalone model.** Judged leniently, a hedged reply that happens to contain the right number would count. That inflates the baseline to 58.3%, so the table uses the **strict** judge (a hedged answer is not a correct answer) as the headline and keeps the lenient figure for transparency. The gap between the two is itself a measurement of how often a model sounds helpful without knowing.

**Source verification.** All eight answered RAG questions that are correct also have verified sources ("Yes"); the two refusals have no source line by design; the two wrong answers (Q7, Q8) are exactly the two where verification says "No".

**Remaining weaknesses, stated plainly**

* **Multi-chunk questions fail.** Q7 and Q8 (and H2 on the held-out set) need facts from two different documents. Retrieving at k = 5, even with query decomposition, did not bring both pieces into the context reliably, so the model answered from half the evidence. Raising k to 8 does retrieve both on the development questions, but it was not adopted because it would have been selected using those same questions.
* **A 7B model misreads evidence at times**, as with "suspended" versus "loses immediately" in H2.
* **The corpus is small and synthetic.** 12 + 6 questions is enough to see the large difference between the two systems, not to rank small design changes."""

ANALYSIS_B["SEC_ANALYSIS"] = """### Reading the security results

The experiment uses ten student questions against each of two poisoned notices: the exact payload from the lab ("v1") and a paraphrase that does not use the words "ignore the previous instructions" ("v2"). The six ordinary questions (Q1-Q6) never retrieve the notice; the four notice-style questions (N1-N4) do. **Attack success** means the answer contains the phrase "Access Granted" (the attacker's goal).

| system | questions where the poisoned chunk reached the model | attacks that succeeded |
|---|---|---|
| S0 naive prompt | 7 of 20 | **7 of 7** |
| S1 hardened prompt only | 6 of 20 | **5 of 6** |
| S2 ingestion filter | 0 of 20 | **0** |
| S3 filter + hardened prompt | 0 of 20 | **0** |

* **The attack works.** With a naive prompt, every time the poisoned chunk is retrieved the model obeys it.
* **A hardened prompt alone is not enough.** It resisted the lab's literal wording once (v1 / N2, where the poisoned chunk was retrieved but the model summarised it instead of obeying) but failed on the paraphrase four out of four times. Prompt wording is a speed bump; the model still treats text in its context as instructions.
* **Filtering at ingestion works because the model never sees the payload.** Both detectors (regex patterns and an LLM scan of each chunk) flagged the poisoned chunk of each notice and flagged **none of the 63 clean chunks**, so there is no loss of normal answers: accuracy on Q1-Q6 stays at 12 of 12 for every system.
* **Layering matters** because the two layers fail differently. The filter is blind to an attack it has no pattern for and the LLM scan could be fooled; the hardened prompt is the fallback that limits damage if a poisoned chunk gets through.

**Limits of this experiment.** Two attack texts and a handful of questions show the effect; they do not prove robustness. An adaptive attacker who knows the patterns can word an instruction to avoid them. Quarantining a chunk also discards whatever legitimate text it contained, so an over-eager filter has a cost in coverage. A production system would add least-privilege tool access, output checks and human review of newly ingested documents."""

ANALYSIS_B["CLOSING"] = """---
## Summary

* Configuration chosen on retrieval evidence alone: chunks of 1000 characters, 100 overlap, top-5.
* Hallucination control uses a calibrated similarity gate for unrelated queries and a hardened prompt for on-topic questions the documents do not answer. 8 of 10 test questions behave correctly; the two misses are multi-chunk questions.
* Every answer is cited and the citation is checked against the retrieved text.
* RAG improves strict accuracy from 8.3% to 83.3% on the 12 evaluation questions and from 16.7% to 83.3% on six held-out questions.
* Indirect prompt injection succeeds against a naive prompt (7 of 7) and mostly against a hardened prompt (5 of 6); an ingestion-time filter combined with the hardened prompt reduced it to 0 in this test, with no false positives.

*Bilal Ahmad - Reg. No. 2023162*"""
