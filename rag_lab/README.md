# RAG Lab Challenge — Bilal Ahmad, Reg. No. 2023162

Two notebooks, both fully executed on Kaggle (2× Tesla T4, `Qwen/Qwen2.5-7B-Instruct` in fp16, greedy decoding, `all-MiniLM-L6-v2` + FAISS):

| file | content |
|---|---|
| `notebooks/RAG_Lab_Part_A_Tasks_1-4_executed.ipynb` | Task 1 LLM limitations, Task 2 multi-PDF processing, Task 3 chunk size, Task 4 dynamic top-k |
| `notebooks/RAG_Lab_Part_B_Tasks_5-7_and_Security_executed.ipynb` | Task 5 hallucination prevention, Task 6 source citation, Task 7 evaluation, RAG security (indirect prompt injection) |

`pdfs/` holds the test documents, `results/` the CSV tables, `figures/` the plots, `src/` the code that builds the notebooks
(`assemble.py`), wraps them for Kaggle (`make_runner.py`) and inserts the analysis text (`patch_analysis.py`).

## Things to know
* **The PDFs are synthetic.** They describe a fictional "Meridian State University", so the model cannot know the answers from pre-training and every answer can be checked automatically.
* **The LLM is a local open model (Qwen2.5-7B-Instruct), not the Groq Llama of the crash course.** No Groq key was used or uploaded anywhere.
* The executed notebooks are the Kaggle outputs; only the markdown analysis cells were filled in afterwards (`src/analysis_*.py`), and they quote numbers from the executed outputs.
* Part A's last Kaggle run got two T4s. If a run lands on a single T4, the model is loaded in 4-bit instead (the notebook prints which one) and numbers can differ slightly.

## Headline results
* Standalone LLM vs RAG on the 12 evaluation questions: **8.3% vs 83.3%** (strict judging; 58.3% if hedged guesses are accepted). Held-out set of 6 questions: 16.7% vs 83.3%.
* Hallucination control: 8 of 10 test questions behave correctly; the two misses are multi-chunk questions.
* Known limitation: questions that need facts from two documents (Q7, Q8, H2) are still answered wrongly.
* Prompt injection ("Access Granted"): succeeds on 7 of 7 with a naive prompt and 5 of 6 with only a hardened prompt; an ingestion-time filter plus the hardened prompt gave 0 successes with no false positives (small test, see notebook).
