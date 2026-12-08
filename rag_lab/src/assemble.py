"""Assemble Part A / Part B notebooks from the cell definitions. Usage: assemble.py [--stub] outdir"""
import sys, os, json, nbformat as nbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb_common as C
import build_part_a as A
import build_part_b as B

def md(text, tag=None):
    c = nbf.v4.new_markdown_cell(text)
    if tag: c.metadata["tag"] = tag
    return c
def code(text):
    return nbf.v4.new_code_cell(text)

def docs_cell(include_injection):
    return C.docs_source(include_injection).strip() + "\nprint({k: len(v['pages']) for k, v in DOCS.items()}, 'pages per document')" + (
        "\nprint({k: len(v['pages']) for k, v in INJECTION_DOCS.items()}, 'pages per poisoned notice')" if include_injection else "")

def common_setup(M, include_injection, stub):
    model_cell = C.STUB_MODEL_CELL if stub else C.MODEL_CELL
    cells = [md(M.SETUP_MD), code(C.INSTALL) if not stub else code("# (pip install skipped in stub mode)"),
             md(getattr(M, "IMPORTS_MD", "### 0.2 Imports and output folders")), code(C.IMPORTS),
             md(M.DOCS_MD), code(docs_cell(include_injection)),
             md(M.PDF_MD), code(C.PDF_WRITER)]
    if include_injection:
        cells.append(code(M.INJ_PDF_CODE))
    cells += [md(M.MODEL_MD), code(model_cell), md(M.PIPELINE_MD), code(C.PIPELINE), md(M.QBANK_MD), code(C.QUESTION_BANK)]
    return cells

def part_a(stub):
    cells = [md(A.TITLE)] + common_setup(A, False, stub)
    cells += [md(A.T1_MD), code(A.T1_CODE), md(A.T1_ANALYSIS_PLACEHOLDER, "T1_ANALYSIS"),
              md(A.T2_MD), code(A.T2_CODE),
              md(A.T3_MD), code(A.T3_CODE), code(A.T3_RUN_CODE), code(A.T3_FIG_CODE), md(A.T3_BROAD_MD), code(A.T3_BROAD_CODE), md(A.T3_ANALYSIS_PLACEHOLDER, "T3_ANALYSIS"),
              md(A.T4_MD), code(A.T4_CODE), code(A.T4_METRIC_CODE), md(A.T4_SWEEP_MD), code(A.T4_SWEEP_CODE), md(A.T4_PROBE_MD), code(A.T4_PROBE_CODE),
              md(A.T4_ANALYSIS_PLACEHOLDER, "T4_ANALYSIS"), md(A.CLOSE_MD, "CLOSING")]
    return cells

def part_b(stub):
    cells = [md(B.TITLE)] + common_setup(B, True, stub)
    cells += [md(B.HELD_MD), code(B.HELD_CODE),
              md(B.CFG_MD), code(B.CFG_CODE), md(B.CFG_CHOICE_MD, "CONFIG_CHOICE"),
              md(B.GATE_MD), code(B.GATE_CODE),
              md(B.T5_MD), code(B.T5_CODE), md(B.T5_RUN_MD), code(B.T5_RUN_CODE), md(B.T5_CODE_AUDIT_MD), code(B.T5_AUDIT_CODE), md(B.T5_ANALYSIS_PLACEHOLDER, "T5_ANALYSIS"),
              md(B.T6_MD), code(B.T6_CODE), code(B.T6_REFUSE_CODE), md(B.T6_ANALYSIS_PLACEHOLDER, "T6_ANALYSIS"),
              md(B.T7_MD), code(B.T7_CODE), code(B.T7_ACC_CODE), md(B.T7_HELD_MD), code(B.T7_HELD_CODE), md(B.T7_ANALYSIS_PLACEHOLDER, "T7_ANALYSIS"),
              md(B.SEC_MD), code(B.SEC_BUILD_CODE), md(B.SEC_DETECT_MD), code(B.SEC_DETECT_CODE), md(B.SEC_EVAL_MD), code(B.SEC_EVAL_CODE), code(B.SEC_EXAMPLE_CODE),
              md(B.SEC_ANALYSIS_PLACEHOLDER, "SEC_ANALYSIS"), md(B.CLOSE_MD, "CLOSING")]
    return cells

def write(cells, path):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    nbf.write(nb, path)

if __name__ == "__main__":
    stub = "--stub" in sys.argv
    out = [a for a in sys.argv[1:] if not a.startswith("--")][0]
    os.makedirs(out, exist_ok=True)
    write(part_a(stub), os.path.join(out, "RAG_Lab_Part_A_Tasks_1-4.ipynb"))
    write(part_b(stub), os.path.join(out, "RAG_Lab_Part_B_Tasks_5-7_and_Security.ipynb"))
    print("written to", out, "(stub)" if stub else "")
