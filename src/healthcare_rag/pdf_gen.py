"""Generate the 10 healthcare PDFs from corpus.py (reproducible fixtures)."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from .corpus import DISCLAIMER, DOCUMENTS


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawString(20 * mm, 14 * mm, "Healthcare RAG evaluation sample — not medical advice")
    canvas.drawRightString(190 * mm, 14 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdfs(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    paths = []
    for spec in DOCUMENTS:
        path = out / f"{spec['doc_id']}.pdf"
        doc = SimpleDocTemplate(str(path), pagesize=A4,
                                title=spec["title"], author="healthcare-rag-eval")
        story = [Paragraph(spec["title"], styles["Title"]), Spacer(1, 6 * mm),
                 Paragraph(f"Document ID: {spec['doc_id']} &nbsp;|&nbsp; "
                           f"Version: {spec['version']} &nbsp;|&nbsp; "
                           f"Audience: {spec['audience']}", styles["Normal"]),
                 Spacer(1, 4 * mm), Paragraph(DISCLAIMER, styles["Italic"]),
                 PageBreak()]
        for heading, paragraphs, key_facts in spec["sections"]:
            story.append(Paragraph(heading, styles["Heading1"]))
            for para in paragraphs:
                story.append(Paragraph(para, styles["BodyText"]))
                story.append(Spacer(1, 3 * mm))
            story.append(Paragraph("Key facts", styles["Heading2"]))
            for fact in key_facts:
                story.append(Paragraph(f"• {fact}", styles["BodyText"]))
            story.append(Spacer(1, 6 * mm))
        story.append(Paragraph("Safety note", styles["Heading1"]))
        story.append(Paragraph(DISCLAIMER, styles["BodyText"]))
        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in generate_pdfs(Path(__file__).resolve().parents[2] / "data" / "pdfs"):
        print(p)
