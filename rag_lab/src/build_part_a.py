"""Cells of notebook Part A (Tasks 1-4)."""
from nb_common import *

TITLE = f"""# RAG Lab Challenge — Part A: Foundations (Tasks 1–4)

**Student:** {STUDENT}  |  **Registration No.:** {REG}
**Lab:** Build an Intelligent Document Assistant Using Retrieval-Augmented Generation (RAG)

This notebook is the first of two. It covers

| Task | Topic |
|---|---|
| 1 | Investigate the limitations of an LLM that has no access to the documents |
| 2 | Multiple-PDF processing (extract → keep document name and page number → chunk) |
| 3 | Impact of chunk size (200 / 500 / 1000 characters) on retrieval, accuracy and speed |
| 4 | Dynamic top-k retrieval (k = 1, 3, 5) and how to read FAISS scores |

Part B continues with hallucination prevention, source citation, the 12-question evaluation and the prompt-injection security exercise.

### The pipeline that is built here (Figure 1 of the lab sheet)
```
PDF documents ─► text extraction (pypdf) ─► chunking (size + overlap, in characters)
      ─► embeddings (sentence-transformers, all-MiniLM-L6-v2) ─► FAISS vector index
User query ─► query embedding ─► top-k retrieval ─► LLM (question + retrieved context) ─► answer with source references
```

### Design decisions you should know about
* **LLM.** The crash-course notebook calls a hosted Llama model through the Groq API. No Groq key is needed here: the notebook runs **Qwen2.5-7B-Instruct locally on the Kaggle GPUs** (fp16 across the two T4s) with *greedy decoding*, so every run is deterministic and the model is the only thing that changed relative to the crash course. The retrieval stack (MiniLM embeddings + FAISS `IndexFlatL2`) is exactly the one from the crash course.
* **Documents.** The lab refers to "the provided university documents". No PDF files were attached to the task, so this notebook *generates* four multi-page PDFs (Student Handbook, Examination Policy, Academic Regulations, Scholarship Policy) for a **fictional** institution, *Meridian State University*. Every fact in them is invented, which is what lets us check answers against a known ground truth. To use real PDFs, drop them into the PDF folder and replace the question bank.
* **Everything is verified by code.** Answers are scored by small, transparent checkers (regular expressions over the facts that must appear), and the "ground truth" page of each fact is found by searching the extracted PDF text, never typed in by hand."""

SETUP_MD = """## 0. Setup

### 0.1 Install the libraries
The crash course installs `groq sentence-transformers faiss-cpu pypdf numpy`. Here the Groq client is not needed (the LLM is local), and `reportlab` is added so that the notebook can create the test PDFs. `torch` and `transformers` are already part of the Kaggle image."""

IMPORTS_MD = """### 0.2 Imports and output folders
Standard scientific-Python imports plus `faiss`. All artefacts (PDFs, figures, CSV tables) are written to `/kaggle/working` so that they appear in the notebook's *Output* tab."""

DOCS_MD = """### 0.3 The university documents (synthetic, fictional institution)
Each document is a list of pages; each page is a list of *(heading, paragraphs)*. The text deliberately contains the situations that the lab asks us to study:
* plain facts (attendance, exam rules, CGPA limits);
* facts that must be **combined from several places** (a missed exam involves the Examination Policy *and* the Academic Regulations; a scholarship on probation involves the Scholarship Policy *and* the Academic Regulations);
* **near-duplicate numbers that act as distractors** (75 % attendance for everyone, 85 % for scholarship holders, 65 % for condonation, 80 % for instructor warnings);
* topics that exist but whose **details are absent** (tuition fee amounts, convocation dress code), so there are genuinely unanswerable questions."""

PDF_MD = """### 0.4 Create the PDF files
`reportlab` renders every logical page of every document to exactly one PDF page, with a running header/footer (university, document title, page number) like a real policy document. We check below that the page counts are as intended."""

MODEL_MD = """### 0.5 Load the embedding model and the LLM
* `all-MiniLM-L6-v2` → 384-dimensional sentence embeddings (as in the crash course). We ask the encoder for **L2-normalised** vectors; this makes the L2 distance and the cosine similarity two views of the same number (see Task 4).
* `Qwen2.5-7B-Instruct` is loaded in fp16 and spread over both T4 GPUs with `device_map="auto"`.
* `chat()` is the single function through which every prompt goes: greedy decoding (`do_sample=False`), so results are reproducible, and it returns the generation time as well.
* One throw-away generation is done first, so that one-off CUDA start-up costs do not pollute the response-time measurements of Task 3."""

PIPELINE_MD = """### 0.6 The RAG building blocks
These are the functions that the rest of the notebook reuses. They are the multi-PDF, metadata-preserving upgrade of the single-PDF code in the crash course:

* `load_pdfs` – extracts text **page by page** from **every** PDF in a folder and records `document` and `page`. A running header/footer line is removed and white-space is normalised.
* `chunk_pages(pages, chunk_size, overlap)` – a sliding window measured in **characters**. It is applied *inside* each page, so a chunk never straddles two pages and therefore always has a single, correct page number. Each chunk keeps `document`, `page`, `chunk_id` and its start offset.
* `RAGIndex` – embeds all chunks, stores them in `faiss.IndexFlatL2` and exposes `retrieve(query, k)` where **k is an argument** (Task 4). It returns, for every hit, the squared-L2 *distance* (lower = better) and the derived cosine *similarity* (higher = better)."""

QBANK_MD = """### 0.7 Question bank and automatic checkers
Twelve questions (Q1–Q12) cover the five behaviours the lab cares about: explicit facts, facts needing several chunks, a question with a **false assumption**, and questions whose answer is **not in the documents**. For every question the bank stores

* a `must` list – regular expressions that a correct answer has to contain (e.g. `75 %` for Q1);
* `evidence` – *(document, phrase to locate the page, key phrase)*. The page that really contains the fact is **found by searching the PDF text**; it is the ground truth for retrieval relevance and for checking citations later;
* `kind` – `answer`, or `refuse` when the correct behaviour is to decline.

`judge()` turns an answer into correct / not correct. For `refuse` questions a correct refusal counts as correct, as the lab requires. `classify_no_context()` produces the four Task-1 labels (*correct, incorrect, unsupported, unavailable*) for answers produced without any document."""

T1_MD = """---
## Task 1 — Investigate the limitations of an LLM

**Goal.** Ask the LLM five questions about the university documents **without giving it any document context**, record the answers and label each one as

| Label | Meaning |
|---|---|
| **correct** | states the true fact from the documents |
| **incorrect** | a confident, specific claim that contradicts the documents |
| **unsupported** | a plausible-sounding or hedged claim that nothing can verify (it may match by luck) |
| **unavailable** | the model admits it cannot know |

The five questions (Q1–Q5) are the same ones used again in Task 3, which lets us compare "no documents" with "with retrieval" later. The label is assigned by `classify_no_context()` using the known ground truth, and the full answers are printed so you can check the labels by eye."""

T1_CODE = r'''GROUND_TRUTH = {
    "Q1": "75% (Student_Handbook, p.2)", "Q2": "15 minutes before the start (Examination_Policy, p.2)",
    "Q3": "2.00 (Academic_Regulations, p.1)", "Q4": "3.00 (Scholarship_Policy, p.2)",
    "Q5": "within 7 days; fee Rs. 2,000 (Examination_Policy, p.5)"}
TASK1_IDS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

rows = []
for qid in TASK1_IDS:
    q = QUESTIONS[qid]
    ans, secs = chat([{"role": "user", "content": q["q"]}], max_new_tokens=220)      # NO context is supplied
    rows.append(dict(id=qid, question=q["q"], ground_truth=GROUND_TRUTH[qid], llm_answer=ans,
                     label=classify_no_context(ans, q), seconds=round(secs, 1)))
    print("=" * 110)
    print(f"{qid}: {q['q']}\nGROUND TRUTH: {GROUND_TRUTH[qid]}\nLLM ANSWER (no documents):\n{textwrap.fill(ans, 110)}\nLABEL -> {rows[-1]['label'].upper()}")

task1 = pd.DataFrame(rows)
task1.to_csv(RES_DIR / "task1_llm_without_documents.csv", index=False)
print("\nLabel counts:", task1["label"].value_counts().to_dict())
display(task1[["id", "question", "ground_truth", "label"]])'''

T1_ANALYSIS_PLACEHOLDER = "[[T1_ANALYSIS]]"

T2_MD = """---
## Task 2 — Multiple-PDF processing

**Goal.** Replace the single-PDF code of the crash course (`PdfReader("samplerag.pdf")`, one big string, `text[i:i+300]`) by a pipeline that

1. extracts the text of **each** PDF in a folder,
2. identifies the **document name**,
3. **retains page numbers**, and
4. divides the text into chunks, where **each chunk keeps its source information**.

The key change is that text is no longer concatenated into one string: the unit of processing is *one page of one document*, and chunking happens inside the page. For this section we use a working configuration of **500 characters with 50 characters of overlap**; Task 3 compares other sizes.

Below: (a) one row per document, (b) examples in the exact output format requested by the lab, and (c) automatic integrity checks proving that every chunk's text is really a piece of the page it claims to come from."""

T2_CODE = r'''CHUNK_SIZE, OVERLAP = 500, 50
chunks = chunk_pages(PAGES, CHUNK_SIZE, OVERLAP)

# (a) overview per document
per_doc = (pd.DataFrame(chunks).groupby("document")
           .agg(pages=("page", "nunique"), chunks=("chunk_id", "count"), avg_chunk_chars=("content", lambda s: round(s.str.len().mean()))))
per_doc["characters"] = [sum(len(r["text"]) for r in PAGES if r["document"] == d) for d in per_doc.index]
display(per_doc)
print(f"Total: {per_doc.shape[0]} documents, {len(PAGES)} pages, {len(chunks)} chunks")

# (b) examples in the lab's output format
print("\n--- Example output (format requested by the lab) ---\n")
for c in [c for c in chunks if c["document"] == "Examination_Policy" and c["page"] == 3][:2]:
    show_chunk(c)
for c in [c for c in chunks if c["document"] == "Scholarship_Policy" and c["page"] == 2][:1]:
    show_chunk(c)
for c in [c for c in chunks if c["document"] == "Student_Handbook" and c["page"] == 2][:1]:
    show_chunk(c)

# (c) integrity checks
page_text = {(r["document"], r["page"]): r["text"] for r in PAGES}
assert all(c["content"] in page_text[(c["document"], c["page"])] for c in chunks), "a chunk is not a substring of its page"
assert all(set(c) >= {"document", "page", "chunk_id", "content"} for c in chunks)
assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))
print("Integrity checks passed: every chunk is a substring of its own page and carries document, page and chunk ID.")'''

T3_MD = """---
## Task 3 — Investigate the impact of chunk size

**Goal.** Build three separate FAISS indexes with different chunk sizes (in **characters**) and ask the **same five questions** (Q1–Q5) with each:

| Experiment | Chunk size (characters) | Overlap (characters) |
|---|---|---|
| A | 200 | 0 |
| B | 500 | 50 |
| C | 1000 | 100 |

**What is measured** (top-k with k = 3 in every experiment, same prompt, same LLM):

* **Retrieval relevance** – two numbers per question: *fact hit@3* (does at least one retrieved chunk of the right document contain the key phrase of the supporting fact?) and *page precision@3* (what share of the three retrieved chunks come from a page that truly contains the evidence?). Both use the ground truth that the PDFs themselves provide.
* **Answer accuracy** – the LLM answers from the retrieved chunks; `judge()` checks the answer against the facts that must appear.
* **Response time** – retrieval time (query embedding + FAISS search) and generation time, measured separately, plus the one-off index build time.

The prompt is a plain grounded prompt (use only the context, say so if it is missing). Hallucination controls and citations come in Part B, so that Task 3 isolates the effect of chunk size alone."""

T3_CODE = r'''BASIC_SYSTEM = ("You are a helpful assistant for university students. Answer the question using only the context below. "
                "If the context does not contain the answer, say that you do not know. Be concise.")

def build_context(hits):
    return "\n\n".join(f"[{h['rank']}] ({h['document']}.pdf, page {h['page']}) {h['content']}" for h in hits)

def rag_answer_basic(index, question, k=3, max_new_tokens=160):
    t0 = time.perf_counter(); hits = index.retrieve(question, k); t_ret = time.perf_counter() - t0
    msgs = [{"role": "system", "content": BASIC_SYSTEM},
            {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"}]
    ans, t_gen = chat(msgs, max_new_tokens)
    return dict(hits=hits, answer=ans, t_retrieve=t_ret, t_generate=t_gen)

CONFIGS = {"A": dict(size=200, overlap=0), "B": dict(size=500, overlap=50), "C": dict(size=1000, overlap=100)}
INDEXES = {}
for name, cfg in CONFIGS.items():
    INDEXES[name] = RAGIndex(chunk_pages(PAGES, cfg["size"], cfg["overlap"]), label=name)

build = pd.DataFrame([dict(experiment=n, chunk_size=CONFIGS[n]["size"], overlap=CONFIGS[n]["overlap"], chunks=len(ix.chunks),
                           avg_chars=round(np.mean([len(c["content"]) for c in ix.chunks])), index_build_s=round(ix.build_seconds, 2))
                      for n, ix in INDEXES.items()])
print("Three FAISS indexes were built from the same", len(PAGES), "pages:")
display(build)'''

T3_RUN_CODE = r'''K3 = 3
rows = []
for name, ix in INDEXES.items():
    for qid in TASK1_IDS:
        q = QUESTIONS[qid]
        r = rag_answer_basic(ix, q["q"], K3)
        m = retrieval_metrics(r["hits"], q)
        rows.append(dict(experiment=name, id=qid, fact_hit=m["fact_hit"], page_precision=round(m["page_prec"], 2),
                         top1_distance=round(r["hits"][0]["distance"], 3), correct=int(judge(r["answer"], q)),
                         retrieve_ms=round(r["t_retrieve"] * 1000, 1), generate_s=round(r["t_generate"], 2),
                         total_s=round(r["t_retrieve"] + r["t_generate"], 2), prompt_chars=len(build_context(r["hits"])),
                         answer=r["answer"]))
t3 = pd.DataFrame(rows)
t3.to_csv(RES_DIR / "task3_chunk_size_per_question.csv", index=False)

summary3 = (t3.groupby("experiment")
            .agg(fact_hit_at_3=("fact_hit", "mean"), page_precision_at_3=("page_precision", "mean"),
                 answer_accuracy=("correct", "mean"), retrieve_ms=("retrieve_ms", "mean"), generate_s=("generate_s", "mean"),
                 total_s=("total_s", "mean"), prompt_chars=("prompt_chars", "mean")).round(3))
summary3 = build.set_index("experiment")[["chunk_size", "overlap", "chunks"]].join(summary3)
summary3.to_csv(RES_DIR / "task3_chunk_size_summary.csv")
print("Per-question results (k = 3):")
display(t3.drop(columns=["answer"]))
print("Summary per experiment (mean over the five questions):")
display(summary3)'''

T3_FIG_CODE = r'''fig, ax = plt.subplots(1, 3, figsize=(15, 4))
x = np.arange(3); w = 0.38; labels = [f"{n}\n{CONFIGS[n]['size']}/{CONFIGS[n]['overlap']}" for n in summary3.index]
ax[0].bar(x - w/2, summary3["fact_hit_at_3"], w, label="fact hit@3"); ax[0].bar(x + w/2, summary3["page_precision_at_3"], w, label="page precision@3")
ax[0].set_title("Retrieval relevance"); ax[0].set_ylim(0, 1.05); ax[0].legend()
ax[1].bar(x, summary3["answer_accuracy"], 0.5, color="tab:green"); ax[1].set_title("Answer accuracy (5 questions)"); ax[1].set_ylim(0, 1.05)
ax[2].bar(x - w/2, summary3["retrieve_ms"] / 1000, w, label="retrieval"); ax[2].bar(x + w/2, summary3["generate_s"], w, label="generation")
ax[2].set_title("Mean time per question (s)"); ax[2].legend()
for a in ax: a.set_xticks(x); a.set_xticklabels(labels); a.set_xlabel("experiment: size/overlap (chars)")
plt.tight_layout(); plt.savefig(FIG_DIR / "task3_chunk_size.png", dpi=110); plt.show()

print("Retrieved context for Q5 (re-evaluation) in each experiment - what the LLM actually saw:")
for name, ix in INDEXES.items():
    h = ix.retrieve(QUESTIONS["Q5"]["q"], 3)
    print(f"\n--- Experiment {name}: {[(x['document'], x['page'], round(x['distance'], 3)) for x in h]}")
    print(textwrap.fill(h[0]["content"], 110))'''

T3_BROAD_MD = """### Supplementary check: retrieval quality on all twelve questions
Five questions are a small sample, so the retrieval step is repeated for the **ten questions that have evidence in the documents** (Q10 and Q11 are unanswerable by design). Retrieval needs no LLM, so this costs almost nothing."""

T3_BROAD_CODE = r'''rows = []
for name, ix in INDEXES.items():
    for qid, q in QUESTIONS.items():
        if not q["evidence"]:
            continue
        m = retrieval_metrics(ix.retrieve(q["q"], 3), q)
        rows.append(dict(experiment=name, id=qid, type=q["type"], **m))
broad = pd.DataFrame(rows)
display(broad.groupby("experiment")[["fact_cov", "fact_hit", "page_prec"]].mean().round(3))
display(broad.pivot_table(index="type", columns="experiment", values="fact_hit", aggfunc="mean").round(2).rename_axis("fact hit@3 by question type"))
broad.to_csv(RES_DIR / "task3_retrieval_all_questions.csv", index=False)'''

T3_ANALYSIS_PLACEHOLDER = "[[T3_ANALYSIS]]"

T4_MD = """---
## Task 4 — Dynamic top-k retrieval

**Goal.** The retrieval function must let the user choose how many chunks are retrieved. `RAGIndex.retrieve(query, k)` already takes `k` as an argument (it clamps `k` to `[1, number of chunks]`). Here it is tested with **k = 1, 3 and 5** on configuration B, and for each result we display the retrieved chunks, their scores, document names and page numbers.

### How to read the scores — the part that is easy to get wrong
The index is `faiss.IndexFlatL2`. Its search returns the **squared Euclidean (L2) distance** between the query vector and each chunk vector, so

* **a LOWER distance means a BETTER match** (0 would be an identical vector) and results are sorted in *ascending* order of distance;
* because our vectors are unit length, `squared_L2 = 2 − 2·cosine`, i.e. `cosine = 1 − distance / 2`. The `similarity` column is that cosine: **HIGHER is better** there. The two columns always tell the same story.

(With `IndexFlatIP`, the inner-product index, the score is the cosine itself and *higher* is better. A cell further down shows both indexes returning the same ranking, to make the difference concrete.)"""

T4_CODE = r'''def show_hits(hits, width=95):
    df = pd.DataFrame([{"rank": h["rank"], "distance (L2², lower=better)": round(h["distance"], 4),
                        "cosine (higher=better)": round(h["similarity"], 4), "document": h["document"] + ".pdf",
                        "page": h["page"], "chunk_id": h["chunk_id"], "content": h["content"][:width] + ("…" if len(h["content"]) > width else "")}
                       for h in hits])
    display(df)

IX = INDEXES["B"]
demo_q = QUESTIONS["Q1"]["q"]
print("QUESTION:", demo_q)
demo = {}
for k in (1, 3, 5):
    demo[k] = rag_answer_basic(IX, demo_q, k)
    print(f"\n{'=' * 100}\nk = {k}   (retrieval {demo[k]['t_retrieve'] * 1000:.1f} ms, generation {demo[k]['t_generate']:.2f} s)")
    show_hits(demo[k]["hits"])
    print("ANSWER:", demo[k]["answer"], "| correct:", judge(demo[k]["answer"], QUESTIONS["Q1"]))'''

T4_METRIC_CODE = r'''# Proof that the two views agree: cosine = 1 - d/2, and an inner-product index gives the same ranking
ip_index = faiss.IndexFlatIP(IX.vectors.shape[1]); ip_index.add(IX.vectors)
qv = embed([demo_q])
D_ip, I_ip = ip_index.search(qv, 5)
D_l2, I_l2 = IX.index.search(qv, 5)
print("IndexFlatL2 ids :", I_l2[0].tolist(), " squared distances:", np.round(D_l2[0], 3).tolist(), " (ascending: best first)")
print("IndexFlatIP ids :", I_ip[0].tolist(), " cosine scores    :", np.round(D_ip[0], 3).tolist(), " (descending: best first)")
print("max |(1 - d/2) - cosine| =", float(np.abs((1 - D_l2[0] / 2) - D_ip[0]).max()), "-> identical ranking:", I_l2[0].tolist() == I_ip[0].tolist())'''

T4_SWEEP_MD = """### Does the choice of k change answer quality? (all twelve questions)
To answer the challenge question with data instead of opinion, every question is asked with k = 1, 3 and 5 as the lab requires, and — to see where trouble starts — also with **k = 10 and k = 20** (same index, same prompt). We record whether the retrieved text contains the evidence, whether the answer is correct, and how long the LLM takes (a bigger context is a longer prompt). The code then lists automatically every question whose answer was correct at a smaller k and wrong at a larger one."""

T4_SWEEP_CODE = r'''KS = (1, 3, 5, 10, 20)
rows = []
for qid, q in QUESTIONS.items():
    for k in KS:
        r = rag_answer_basic(IX, q["q"], k)
        m = retrieval_metrics(r["hits"], q)
        rows.append(dict(id=qid, type=q["type"], k=k, fact_cov=m["fact_cov"], page_prec=m["page_prec"],
                         correct=int(judge(r["answer"], q)), generate_s=round(r["t_generate"], 2),
                         prompt_chars=len(build_context(r["hits"])), answer=r["answer"]))
sweep = pd.DataFrame(rows)
sweep.to_csv(RES_DIR / "task4_topk_sweep.csv", index=False)
agg = sweep.groupby("k").agg(answer_accuracy=("correct", "mean"), fact_coverage=("fact_cov", "mean"),
                              page_precision=("page_prec", "mean"), generate_s=("generate_s", "mean"), prompt_chars=("prompt_chars", "mean")).round(3)
display(agg)
piv = sweep.pivot(index="id", columns="k", values="correct").loc[list(QUESTIONS)]
display(piv.rename_axis("correct? (1 = yes)"))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].plot(agg.index, agg["fact_coverage"], "o-", label="fact coverage"); ax[0].plot(agg.index, agg["page_precision"], "s-", label="page precision")
ax[0].plot(agg.index, agg["answer_accuracy"], "^-", label="answer accuracy"); ax[0].set_ylim(0, 1.05); ax[0].set_title("Quality vs k"); ax[0].legend()
ax[1].plot(agg.index, agg["generate_s"], "o-", color="tab:red"); ax[1].set_title("Generation time (s) vs k")
ax[2].plot(agg.index, agg["prompt_chars"], "o-", color="tab:purple"); ax[2].set_title("Prompt context length (chars) vs k")
for a in ax: a.set_xticks(list(KS)); a.set_xlabel("k")
plt.tight_layout(); plt.savefig(FIG_DIR / "task4_topk_sweep.png", dpi=110); plt.show()

flips = []
for qid in piv.index:
    seq = [int(piv.loc[qid, k]) for k in KS]
    for i in range(1, len(KS)):
        if seq[i] == 0 and max(seq[:i]) == 1:
            flips.append((qid, KS[i])); break
print("Questions that were answered correctly with fewer chunks but wrongly with more chunks (question, first k where it broke):", flips or "none")
for qid, k_bad in flips:
    k_good = max(k for k in KS if k < k_bad and piv.loc[qid, k] == 1)
    for k in (k_good, k_bad):
        row = sweep[(sweep.id == qid) & (sweep.k == k)].iloc[0]
        print(f"\n{qid} k={k} correct={bool(row.correct)}  ANSWER: {textwrap.fill(row.answer, 105, subsequent_indent='   ')}")'''

T4_PROBE_MD = """### Can retrieving more chunks reduce answer quality? A demonstration
More chunks can only help when the extra chunks are *relevant*. When a question is **ambiguous or collides with near-duplicate facts** (our documents deliberately contain several attendance thresholds and several credit-hour limits), larger k pulls in the competing numbers and the LLM has to decide between them. The probe questions below are phrased in the way a student would naturally ask them, without the disambiguating words. Each probe stores the right value (`must`) and the competing values that other chunks contain (`must_not`). Two things are checked separately: does the answer **state the right value**, and does it stay **focused** (no competing value mentioned)?"""

T4_PROBE_CODE = r'''PROBES = {
 "P1": dict(kind="answer", q="What is the minimum attendance requirement at Meridian State University?",
            must=[r"75\s?%"], must_not=[r"(?<![\d.])(85|65|80)\s?%"],
            note="general rule is 75%; other chunks mention 85% (scholarship), 65% (condonation), 80% (instructor warning)"),
 "P2": dict(kind="answer", q="What CGPA do I need at Meridian State University?",
            must=[r"2\.00"], must_not=[r"3\.00|3\.50|2\.50|2\.25|3\.80"],
            note="to graduate: 2.00; other chunks mention 3.00 (merit scholarship), 2.50, 2.25, 3.50 (honours), 3.80"),
 "P3": dict(kind="answer", q="How many credit hours can I register for at Meridian State University?",
            must=[r"\b18\b"], must_not=[r"(?<![\d])(60|130)\b"],
            note="regular semester maximum is 18; other chunks mention 12, 9, 15, 60, 130"),
}
rows = []
for pid, p in PROBES.items():
    for k in KS:
        r = rag_answer_basic(IX, p["q"], k)
        states = all(re.search(m, r["answer"], re.I) for m in p["must"]); distract = any(re.search(m, r["answer"]) for m in p["must_not"])
        rows.append(dict(id=pid, k=k, states_right_value=int(states), distractor_mentioned=int(distract), focused_correct=int(states and not distract),
                         answer=r["answer"], chunks=[(h["document"], h["page"]) for h in r["hits"]]))
probe = pd.DataFrame(rows)
probe.to_csv(RES_DIR / "task4_probe_questions.csv", index=False)
for col, title in [("states_right_value", "answer states the right value (1 = yes)"), ("distractor_mentioned", "answer also mentions a competing value (1 = yes)"),
                   ("focused_correct", "focused and correct: right value and no distractor (1 = yes)")]:
    display(probe.pivot(index="id", columns="k", values=col).rename_axis(title))

def fc(pid, k): return int(probe[(probe.id == pid) & (probe.k == k)].focused_correct.iloc[0])
degraded = [pid for pid in PROBES if any(fc(pid, a) == 1 and any(fc(pid, b) == 0 for b in KS if b > a) for a in KS)]
print("Probes that were focused and correct at some k but lost quality at a larger k:", degraded or "none")
for pid in (degraded or list(PROBES)[:2]):
    print("\n" + "=" * 100 + f"\n{pid}: {PROBES[pid]['q']}\n(note: {PROBES[pid]['note']})")
    for k in KS:
        row = probe[(probe.id == pid) & (probe.k == k)].iloc[0]
        print(f"\n  k={k}  right value: {bool(row.states_right_value)}  competing value mentioned: {bool(row.distractor_mentioned)}  chunks={row.chunks}\n  ANSWER: {textwrap.fill(row.answer, 105, subsequent_indent='          ')}")'''

T4_ANALYSIS_PLACEHOLDER = "[[T4_ANALYSIS]]"

CLOSE_MD = "[[CLOSING]]"
