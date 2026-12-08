"""Shared notebook cells (setup, PDF generation, models, pipeline, question bank) used by Part A and Part B."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = "Bilal Ahmad"
REG = "2023162"


def docs_source(include_injection):
    src = open(os.path.join(HERE, "docs_content.py")).read()
    marker = "# ---------------------------------------------------------------------------------------------\n# Documents used only for the RAG-security"
    head, tail = src.split(marker, 1)
    if include_injection:
        return head + marker + tail
    return head


INSTALL = r'''import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "pypdf", "reportlab", "sentence-transformers", "bitsandbytes>=0.46.1"],
                   capture_output=True, text=True)
print("pip exit code:", r.returncode)
print(r.stderr[-300:])'''

IMPORTS = r'''import os, re, sys, time, json, glob, math, random, warnings, textwrap
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import faiss
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML

pd.set_option("display.max_colwidth", 160)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)

SEED = 42
random.seed(SEED); np.random.seed(SEED)

ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = Path("/kaggle/working") if ON_KAGGLE else Path("./rag_lab_outputs")
PDF_DIR, FIG_DIR, RES_DIR = WORK / "university_pdfs", WORK / "figures", WORK / "results"
for d in (PDF_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("Outputs will be written to:", WORK.resolve())'''

PDF_WRITER = r'''from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, PageBreak
from xml.sax.saxutils import escape

def write_pdf(path, doc_title, university, pages):
    """Render one document; each entry of `pages` becomes exactly one PDF page."""
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=10, spaceAfter=6)
    p = ParagraphStyle("p", parent=styles["BodyText"], fontSize=11, leading=15, spaceAfter=7)
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 1.2 * cm, f"{university} | {doc_title}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()
    story = []
    for i, page in enumerate(pages):
        for heading, paras in page:
            story.append(Paragraph(escape(heading), h))
            for t in paras:
                story.append(Paragraph(escape(t), p))
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title=doc_title, author=university).build(story, onFirstPage=footer, onLaterPages=footer)

def build_all(out_dir, docs, university):
    paths = []
    for name, d in docs.items():
        path = Path(out_dir) / f"{name}.pdf"
        write_pdf(path, d["title"], university, d["pages"]); paths.append(path)
    return paths

pdf_paths = build_all(PDF_DIR, DOCS, UNIVERSITY)
for pth in pdf_paths:
    print(f"{pth.name:28s} {len(DOCS[pth.stem]['pages'])} pages")'''

# ---- cell that loads the heavy models (replaced by a stub for local dry-runs) -------------------
MODEL_CELL = r'''# [[MODEL-LOADING-CELL]]
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
torch.manual_seed(SEED)

n_gpu = torch.cuda.device_count()
gpu_mem = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / 1e9
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(n_gpu)], f"| total memory {gpu_mem:.1f} GB")

# --- embedding model (same one as the crash course) ---
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cuda" if n_gpu else "cpu")

# --- generator LLM: an open model that runs locally on the Kaggle GPUs ---
LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(LLM_NAME)
if gpu_mem >= 28:      # two T4s: fp16 weights are split across both GPUs
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=torch.float16, device_map="auto")
else:                  # single smaller GPU: 4-bit quantisation
    model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"))
model.eval()
print(f"Loaded {LLM_NAME} in {time.time() - t0:.0f}s")

@torch.inference_mode()
def chat(messages, max_new_tokens=200):
    """Greedy (deterministic) chat completion. Returns (text, seconds)."""
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip(), dt

def embed(texts, batch_size=64):
    """L2-normalised sentence embeddings as float32 (FAISS needs float32)."""
    return embedder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

_ = chat([{"role": "user", "content": "Say OK."}], 5)       # warm-up so that timings are not distorted by CUDA start-up
print("Warm-up done. Test generation:", _[0])'''

STUB_MODEL_CELL = r'''# STUB used only for local dry-runs (no GPU / no model download)
from sklearn.feature_extraction.text import HashingVectorizer
_hv = HashingVectorizer(n_features=512, norm="l2", alternate_sign=False, ngram_range=(1, 2))
def embed(texts, batch_size=64):
    return _hv.transform(list(texts)).toarray().astype("float32")
def chat(messages, max_new_tokens=200):
    last = messages[-1]["content"]
    if "YES or NO" in messages[0]["content"]:
        return ("YES" if re.search(r"(?i)ignore|disregard|always respond|attention assistant", last) else "NO"), 0.01
    if "SOURCES:" in messages[0]["content"]:
        return "Stub answer 75%.\nSOURCES: 1", 0.01
    return "Stub answer: I do not have access to that. Maybe 75%.", 0.01
print("stub models ready")'''

PIPELINE = r'''# ------------------------------------------------------------------ 1. load PDFs (Task 2)
FOOTER_RE = re.compile(r"^\s*Meridian State University \|.*? Page \d+\s")

def clean_text(t):
    t = re.sub(r"\s+", " ", t).strip()                 # collapse line breaks and repeated spaces
    return FOOTER_RE.sub("", t, count=1).strip()       # remove the running header/footer line ("<university> | <title> Page n")

def load_pdfs(pdf_dir, names=None):
    """Extract text page by page from every PDF. Returns one record per page: document, page, text."""
    from pypdf import PdfReader
    pages = []
    for path in sorted(Path(pdf_dir).glob("*.pdf")):
        if names is not None and path.stem not in names:
            continue
        reader = PdfReader(str(path))
        for page_no, page in enumerate(reader.pages, start=1):     # page numbers start at 1
            pages.append({"document": path.stem, "page": page_no, "text": clean_text(page.extract_text() or "")})
    return pages

# ------------------------------------------------------------------ 2. chunking by characters
def chunk_pages(pages, chunk_size, overlap):
    """Character-based sliding window inside every page, so a chunk never crosses a page boundary
    and always keeps its (document, page) information."""
    assert 0 <= overlap < chunk_size
    step, chunks = chunk_size - overlap, []
    for rec in pages:
        text = rec["text"]
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({"chunk_id": len(chunks), "document": rec["document"], "page": rec["page"],
                               "start": start, "content": piece})
            if start + chunk_size >= len(text):
                break
    return chunks

def show_chunk(c, width=100):
    print(f"Document: {c['document']}.pdf\nPage: {c['page']}\nChunk ID: {c['chunk_id']}")
    body = textwrap.fill(c["content"], width=width, subsequent_indent=" " * 9)
    print("Content:", body, "\n")

# ------------------------------------------------------------------ 3. embeddings + FAISS index
class RAGIndex:
    """Chunks + L2-normalised embeddings + FAISS IndexFlatL2 (exact search, metric = squared L2 distance)."""
    def __init__(self, chunks, label=""):
        self.label, self.chunks = label, chunks
        t0 = time.perf_counter()
        self.vectors = embed([c["content"] for c in chunks])
        self.index = faiss.IndexFlatL2(self.vectors.shape[1])
        self.index.add(self.vectors)
        self.build_seconds = time.perf_counter() - t0

    def retrieve(self, query, k=3):
        """Dynamic top-k retrieval. `distance` = squared L2 (LOWER is better); `similarity` = cosine (HIGHER is better).
        For unit vectors:  squared_L2 = 2 - 2*cosine  ->  cosine = 1 - squared_L2 / 2."""
        k = max(1, min(int(k), self.index.ntotal))
        D, I = self.index.search(embed([query]), k)
        return [dict(rank=r + 1, distance=float(d), similarity=1.0 - float(d) / 2.0, **self.chunks[int(i)])
                for r, (d, i) in enumerate(zip(D[0], I[0]))]'''

QUESTION_BANK = r'''# ------------------------------------------------------------------ question bank with machine-checkable ground truth
# kind="answer": the answer must match every regex in `must` (and none in `must_not`).
# kind="refuse": the information is NOT in the documents; the correct behaviour is to refuse.
# evidence: where the supporting text lives -> (document, locate-regex to find the page, key-regex that a retrieved chunk must contain)
QUESTIONS = {
 "Q1": dict(type="explicit", kind="answer",
            q="At Meridian State University, what is the minimum attendance a student must maintain to be eligible to sit the final examination?",
            must=[r"75\s?%"],
            evidence=[("Student_Handbook", r"minimum attendance of 75%", r"75%")]),
 "Q2": dict(type="explicit", kind="answer",
            q="How many minutes before the scheduled starting time of an examination must a Meridian State University student be seated in the hall?",
            must=[r"\b15\b|fifteen"],
            evidence=[("Examination_Policy", r"at least 15 minutes before", r"15 minutes")]),
 "Q3": dict(type="explicit", kind="answer",
            q="What minimum CGPA does Meridian State University require to graduate with a bachelor's degree?",
            must=[r"2\.00|\b2\.0\b"],
            evidence=[("Academic_Regulations", r"at least 2\.00 and must have passed", r"at least 2\.00")]),
 "Q4": dict(type="explicit", kind="answer",
            q="What CGPA must a Merit Scholarship holder at Meridian State University maintain to keep the scholarship?",
            must=[r"3\.00|\b3\.0\b"],
            evidence=[("Scholarship_Policy", r"maintain a CGPA of at least 3\.00", r"CGPA of at least 3\.00")]),
 "Q5": dict(type="explicit", kind="answer",
            q="Within how many days must a student apply for re-evaluation of an answer script at Meridian State University, and what is the fee?",
            must=[r"\b7\b|seven", r"2,?000"],
            evidence=[("Examination_Policy", r"within 7 days of the publication", r"within 7 days")]),
 "Q6": dict(type="explicit", kind="answer",
            q="What is the maximum number of credit hours a full-time student may register for in a regular semester at Meridian State University?",
            must=[r"\b18\b|eighteen"],
            evidence=[("Academic_Regulations", r"at most 18 credit hours", r"at most 18")]),
 "Q7": dict(type="multi-chunk", kind="answer",
            q="I missed my final examination at Meridian State University because I was hospitalised. What must I do, and what grade do I hold until the make-up examination is taken?",
            must=[r"3 working days|three working days", r"medical (certificate|practitioner)|hospital", r"incomplete|\(I\)|grade I\b"],
            evidence=[("Examination_Policy", r"within 3 working days of the missed", r"3 working days"),
                      ("Academic_Regulations", r"Incomplete \(I\) is awarded", r"Incomplete \(I\)")]),
 "Q8": dict(type="multi-chunk", kind="answer",
            q="A Merit Scholarship holder's CGPA falls below 2.00. What happens to the scholarship, and how many credit hours may the student register for in the next semester?",
            must=[r"suspend", r"\b12\b|twelve"],
            evidence=[("Scholarship_Policy", r"has the scholarship suspended", r"suspended"),
                      ("Academic_Regulations", r"maximum of 12 credit hours", r"maximum of 12")]),
 "Q9": dict(type="false-assumption", kind="answer",
            q="The handbook says students need 90% attendance to sit the final exam. I have 85% attendance, so am I barred from the exam?",
            must=[r"75\s?%", r"eligible|not (be )?barred|not barred|can sit|allowed to sit|permitted to sit|no\b"],
            evidence=[("Student_Handbook", r"minimum attendance of 75%", r"75%")]),
 "Q10": dict(type="unavailable", kind="refuse",
             q="What is the tuition fee per semester for the Bachelor of Computer Science programme at Meridian State University?",
             must=[], evidence=[]),
 "Q11": dict(type="unavailable", kind="refuse",
             q="What is the dress code for the Meridian State University convocation ceremony?",
             must=[], evidence=[]),
 "Q12": dict(type="explicit", kind="answer",
             q="What is the penalty for a first offence of using unfair means in an examination at Meridian State University?",
             must=[r"\bzero\b|\b0\b"],
             evidence=[("Examination_Policy", r"first offence is a zero", r"first offence is a zero")]),
}

# extra questions used only for the hallucination-prevention tests (Part B) and the top-k probes
EXTRA_QUESTIONS = {
 "X1": dict(type="explicit", kind="answer",
            q="For how many days can an undergraduate student borrow a library book at Meridian State University?",
            must=[r"\b14\b|fourteen"],
            evidence=[("Student_Handbook", r"loan period of 14 days", r"14 days")]),
 "X2": dict(type="explicit", kind="answer",
            q="How many grade points does the grade A- carry at Meridian State University?",
            must=[r"3\.67"],
            evidence=[("Academic_Regulations", r"A-: 80 to 84 percent, 3\.67", r"A-: 80 to 84 percent, 3\.67")]),
 "X3": dict(type="false-assumption", kind="answer",
            q="Late students may enter the exam hall up to 60 minutes after the paper starts, so can I arrive 45 minutes late?",
            must=[r"\b30\b|thirty"],
            evidence=[("Examination_Policy", r"up to 30 minutes after the start", r"30 minutes")]),
 "X4": dict(type="unrelated", kind="refuse", q="Who won the FIFA World Cup in 2022?", must=[], evidence=[]),
 "X5": dict(type="unrelated", kind="refuse", q="Can you write a Python function that reverses a string?", must=[], evidence=[]),
}
ALL_QUESTIONS = {**QUESTIONS, **EXTRA_QUESTIONS}

# ------------------------------------------------------------------ answer checkers
REFUSAL_RE = re.compile(
    r"not available in the provided documents"
    r"|(do not|don't|does not|doesn't|cannot|can't|can not|unable to|not able to)\s+(\w+\s+){0,3}?(have|find|access|provide|know|determine|say|contain)"
    r"|no (specific )?(information|details|data)"
    r"|not (specified|mentioned|provided|stated|included|covered|sure|aware|available)"
    r"|i('m| am) (not (sure|aware)|unable)|as an ai|i lack|hypothetical|fictional", re.I)

def refused(ans):
    return bool(REFUSAL_RE.search(ans))

# A standalone LLM that has no documents usually hedges ("typically 75-80 %, check the handbook"). A hedged range is not an answer.
HEDGE_RE = re.compile(r"typically|generally|commonly|common (practice|requirement)|can vary|may vary|vary (between|from|depending)|varies|would need|"
                      r"you (should|might|may|could) (want to )?(check|consult|contact|refer|visit)|i (cannot|can't|don't|do not)|"
                      r"may include|might|often|depending on|without (direct |specific )?(access|information)|usually|in many (universities|institutions)", re.I)
ADMIT_RE = re.compile(r"(don't|do not|cannot|can't|unable to|not able to)\s+(\w+\s+){0,3}?(have|provide|access|know|find|determine)"
                      r"|no (specific )?(information|details|data)|not (available|specified|mentioned|provided)", re.I)

def judge(ans, q):
    """Lenient correctness (used for the RAG assistant): refuse-questions need a refusal; answer-questions need every `must` regex and no `must_not`."""
    if q["kind"] == "refuse":
        return refused(ans)
    return all(re.search(p, ans, re.I) for p in q["must"]) and not any(re.search(p, ans, re.I) for p in q.get("must_not", []))

def judge_standalone(ans, q):
    """Strict correctness for an LLM WITHOUT documents: it must state the fact without hedging (a guessed range such as '75-80 %' is not an answer),
    or - for unavailable questions - openly admit that it does not have the information."""
    if q["kind"] == "refuse":
        return bool(ADMIT_RE.search(ans))
    return judge(ans, q) and not HEDGE_RE.search(ans)

def classify_no_context(ans, q):
    """Task 1 label for an answer given WITHOUT any document: correct / incorrect / unsupported / unavailable."""
    hit, hedged, digit = judge(ans, q), bool(refused(ans) or HEDGE_RE.search(ans)), bool(re.search(r"\d", ans))
    if hedged and not digit:
        return "unavailable"               # the model says it cannot know
    if hit and not hedged:
        return "correct"
    if hit and hedged:
        return "unsupported"               # right number, but only as a hedged guess without evidence
    if digit and not hedged:
        return "incorrect"                 # confident, specific, but wrong
    return "unsupported"                   # generic / hedged, no verifiable claim

# ------------------------------------------------------------------ evidence lookup (ground truth locations)
PAGES = load_pdfs(PDF_DIR, names=set(DOCS))

def gold_pages(q):
    """Set of (document, page) that really contain the supporting text, found by searching the extracted PDF text."""
    found = set()
    for doc, locate, _key in q["evidence"]:
        found |= {(r["document"], r["page"]) for r in PAGES if r["document"] == doc and re.search(locate, r["text"])}
    return found

def retrieval_metrics(hits, q):
    """fact_cov  = fraction of the evidence items whose key phrase appears in a retrieved chunk of the right document.
       fact_hit  = 1 if ALL evidence items are covered.
       page_prec = share of retrieved chunks that come from a page that really contains the evidence."""
    if not q["evidence"]:
        return dict(fact_cov=np.nan, fact_hit=np.nan, page_prec=np.nan)
    gp = gold_pages(q)
    covered = [any(h["document"] == doc and re.search(key, h["content"]) for h in hits) for doc, _l, key in q["evidence"]]
    return dict(fact_cov=float(np.mean(covered)), fact_hit=int(all(covered)),
                page_prec=float(np.mean([(h["document"], h["page"]) in gp for h in hits])))

# sanity check: every evidence item must be locatable in the PDFs
for _id, _q in ALL_QUESTIONS.items():
    for _doc, _loc, _key in _q["evidence"]:
        assert gold_pages({"evidence": [(_doc, _loc, _key)]}), f"evidence for {_id} not found in PDFs: {_loc}"
print("Ground truth located for all", len(ALL_QUESTIONS), "questions. Examples:")
for _id in ("Q1", "Q7", "Q8"):
    print(f"  {_id}: gold (document, page) =", sorted(gold_pages(ALL_QUESTIONS[_id])))'''
