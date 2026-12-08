"""Render the documents in docs_content.py to PDF (one logical page == one PDF page)."""
import os, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from xml.sax.saxutils import escape

def write_pdf(path, doc_title, university, pages):
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading2"], spaceBefore=10, spaceAfter=6)
    p = ParagraphStyle("p", parent=styles["BodyText"], fontSize=11, leading=15, spaceAfter=7)
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont("Helvetica", 8)
        canvas.drawString(2*cm, 1.2*cm, f"{university} | {doc_title}")
        canvas.drawRightString(A4[0]-2*cm, 1.2*cm, f"Page {doc.page}")
        canvas.restoreState()
    story = []
    for i, page in enumerate(pages):
        for heading, paras in page:
            story.append(Paragraph(escape(heading), h))
            for t in paras:
                story.append(Paragraph(escape(t), p))
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(path, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm,
                      title=doc_title, author=university).build(story, onFirstPage=footer, onLaterPages=footer)

def build_all(out_dir, docs, university):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, d in docs.items():
        path = os.path.join(out_dir, name + ".pdf")
        write_pdf(path, d["title"], university, d["pages"]); paths.append(path)
    return paths

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from docs_content import DOCS, INJECTION_DOCS, UNIVERSITY
    out = sys.argv[1]
    print(build_all(out, DOCS, UNIVERSITY)); print(build_all(out, INJECTION_DOCS, UNIVERSITY))
