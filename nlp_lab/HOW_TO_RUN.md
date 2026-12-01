# How to run the NLP Lab notebook on a GPU

`nlp_student_feedback_intelligence.ipynb` is fully self-contained: it builds the dataset itself, downloads the
models (BERT sentiment, bert-base-uncased, GPT-2) from Hugging Face, and writes every deliverable next to the notebook.
Runtime: roughly 5–10 minutes on a T4. It also runs on CPU, only slower.

## Option A – Kaggle (what it was prepared for)
1. kaggle.com → **Create → New Notebook → File → Import Notebook** → upload the `.ipynb`.
2. Right-hand panel → **Session options**: **Accelerator = GPU T4 x2** (or P100), **Internet = On**
   (internet needs a phone-verified account; it is required to download the models).
3. **Run All** (or *Save Version → Save & Run All* to run in the background).
4. When done, open the **Output** tab / `/kaggle/working` and download the files listed below
   (or *Download All*).

## Option B – Google Colab
1. colab.research.google.com → **File → Upload notebook** → pick the `.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. Files appear in the left *Files* pane (`/content`); right-click → Download,
   or add a last cell: `!zip -r outputs.zip *.csv *.png *.json REPORT.md` then download `outputs.zip`.

## Deliverables produced (checklist item → file)
| Submission item | File |
|---|---|
| Notebook that runs top to bottom | the executed `.ipynb` (File → Download notebook after running) |
| Dataset ≥100 cleaned records | `student_feedback_clean.csv` (+ `student_feedback_raw.csv`, `train.csv`, `test.csv`) |
| BERT predictions + confidence | `bert_predictions_all.csv`, `bert_predictions_test.csv` |
| GPT-2 experiments | `gpt2_experiments.csv`, `gpt2_continuations_same_samples.csv` |
| GPT vs BERT answers | notebook §4 (markdown cell "Answers") and `REPORT.md` §4 |
| Metrics, confusion matrix, explanation | `metrics_overall.csv`, `metrics_per_class_bert_all.csv`, `confusion_matrices.png`, notebook §5 |
| Dashboard | `dashboard.png` |
| Hybrid system with verified responses | `hybrid_verified_responses.csv`, `gpt2_failure_log.csv`, notebook §7 |
| Final analytical report (incl. important words) | `REPORT.md` (+ `important_terms.png`, `results_summary.json`) |

To get a Word version of the report: `pandoc REPORT.md -o REPORT.docx --resource-path=.`

## Interactive demo
After running §7, call `analyze_feedback(input("Enter student feedback: "))` in a new cell.

## Troubleshooting
* *`CUDA not available` / "none (running on CPU)"* – GPU not enabled; the notebook still works, just slower.
* *Model download errors* – internet is off (Kaggle) or Hugging Face is rate-limiting; turn internet on and re-run.
* Results vary slightly between runs on GPT-2 sampling only where the seed does not fix it (GPU kernels); BERT numbers are deterministic.

## Results already produced
`nlp_lab/results/` holds the outputs of a full GPU run (T4): the executed notebook, datasets, figures,
`REPORT.md` / `REPORT.docx`. `dashboard.png` there is a layout-fixed re-render of the run's numbers;
`gpt2_experiments.csv`, `gpt2_failure_log.csv`, `hybrid_verified_responses.csv` etc. were written on the machine that ran
the notebook and are not in this folder (their content is visible in the executed notebook's outputs).
