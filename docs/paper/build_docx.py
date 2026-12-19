"""Build the IJRSI-format DOCX from FilterGuard_Paper_IJRSI_Draft.md.

Format follows the journal's author guidelines (checked 2026-12-19):
A4, margins top 0.76in / bottom-left-right 0.42in, Times New Roman 12,
single spacing, 12pt space before/after paragraphs, title 18pt bold
centred, authors 12pt bold centred, main headings 14pt bold uppercase
left-aligned without numbering, numbered references.

Run from repo root:  python docs/paper/build_docx.py
"""

import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "FilterGuard_Paper_IJRSI_Draft.md")
OUT = os.path.join(HERE, "FilterGuard_Paper_IJRSI_Draft.docx")

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
sec.top_margin = Inches(0.76)
sec.bottom_margin = Inches(0.42)
sec.left_margin = Inches(0.42)
sec.right_margin = Inches(0.42)
sec.header_distance = Inches(0.24)
sec.footer_distance = Inches(0.28)

style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(12)
style.paragraph_format.space_before = Pt(12)
style.paragraph_format.space_after = Pt(12)
style.paragraph_format.line_spacing = 1.0


def add_rich(text, size=12, bold=False, align=None, italic_all=False):
    """Add a paragraph, honouring **bold** and *italic* inline markers."""
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    parts = re.split(r"(\*\*.+?\*\*|\*.+?\*)", text)
    for part in parts:
        if not part:
            continue
        run = p.add_run(part.strip("*") if part.startswith("*") else part)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        run.bold = bold or part.startswith("**")
        run.italic = italic_all or (part.startswith("*") and not part.startswith("**"))
    return p


def add_table(rows):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = table.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(cell.strip())
            run.font.name = "Times New Roman"
            run.font.size = Pt(10)
            run.bold = i == 0
    doc.add_paragraph()


lines = open(SRC).read().splitlines()
i = 0
while i < len(lines):
    line = lines[i].rstrip()
    i += 1
    if not line.strip() or line.strip() == "---":
        continue
    if line.startswith("# "):
        add_rich(line[2:], size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    elif line.startswith("## "):
        add_rich(line[3:].upper(), size=14, bold=True)
    elif line.startswith("### "):
        add_rich(line[4:], size=12, bold=True)
    elif line.startswith("!["):
        img = re.search(r"\((.+?)\)", line).group(1)
        path = os.path.join(HERE, img)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Inches(5.6))
    elif line.startswith("|"):
        rows = []
        while line.startswith("|"):
            cells = [c for c in line.strip().strip("|").split("|")]
            if not all(set(c.strip()) <= set("-: ") for c in cells):
                rows.append(cells)
            if i >= len(lines):
                break
            line = lines[i].rstrip()
            i += 1
        i -= 1
        add_table(rows)
    elif re.match(r"^\*\*Ansh Chaudhary", line):
        add_rich(line, size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    elif line.startswith("Department of Computer Science"):
        add_rich(line, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    elif line.startswith("\\*Corresponding"):
        add_rich("*Corresponding author", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    elif line.startswith("**Table") or line.startswith("**Figure"):
        add_rich(line, size=11, italic_all=False)
    else:
        add_rich(line)

doc.save(OUT)
print("wrote", OUT)
