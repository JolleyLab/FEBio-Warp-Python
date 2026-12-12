import sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Inches(0.75))
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
for name, size in (("Title", 17), ("Heading 1", 13)):
    s = doc.styles[name]; s.font.name = "Arial"; s.font.size = Pt(size); s.font.bold = True
    s.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = s.element.rPr.rFonts; rf.set(qn("w:ascii"), "Arial"); rf.set(qn("w:hAnsi"), "Arial")
    for a in ("w:asciiTheme", "w:hAnsiTheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    s.paragraph_format.space_before = Pt(12 if name != "Title" else 0); s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.keep_with_next = True

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill); tcPr.append(sh)

def table(header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    def fill(cells, texts, bold=False, italic=False, fillc=None):
        for i, (c, txt) in enumerate(zip(cells, texts)):
            c.width = Inches(widths[i]); c.text = ""
            par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = par.add_run(txt); r.font.size = Pt(9.5); r.bold = bold and (i > 0 or fillc == "DCE6F1"); r.italic = italic
            if fillc: shade(c, fillc)
    fill(t.rows[0].cells, header, bold=True, fillc="DCE6F1")
    for r in rows:
        cells = t.add_row().cells
        fill(cells, r["cells"], bold=r.get("bold", False), italic=r.get("italic", False), fillc="F2F2F2" if r.get("italic") else None)
    return t

def para(text, italic=False, size=11, color=None):
    p = doc.add_paragraph(); r = p.add_run(text); r.italic = italic; r.font.size = Pt(size)
    if color: r.font.color.rgb = RGBColor.from_string(color)
    return p

def bullet(lead, rest):
    p = doc.add_paragraph(style="List Bullet"); r = p.add_run(lead); r.bold = True; p.add_run(rest)
    p.paragraph_format.space_after = Pt(4)

doc.add_paragraph("FEBio on SCI hardware: data-center GPU vs best CPU", style="Title")
para("Nonlinear benchmark, December 10, 2026", italic=True, color="555555")
para("All values are FEBio total run times for the 48³ cube (353k equations, neo-Hookean, 10 load steps to 50% stretch, "
     "30 Newton iterations). Every run matches the desktop CPU double-precision answer: about 1e-15 mm in double, "
     "and 4.8e-7 mm in single or full Newton (the plot file's float32 rounding).")
doc.add_paragraph("Run times", style="Heading 1")
W = [2.3, 1.2, 0.9, 0.9, 0.85, 0.85]
table(["48³ nonlinear", "Best CPU: EPYC 9755", "A800 GPU", "H200 GPU", "A800 vs CPU", "H200 vs CPU"], [
    {"cells": ["BFGS, double", "24.5 s", "9.6 s", "6.2 s", "2.6x", "4.0x"], "bold": True},
    {"cells": ["Full Newton, double", "56.0 s", "22.4 s", "13.1 s", "2.5x", "4.3x"], "bold": True},
    {"cells": ["BFGS, single", "15.6 s", "8.6 s", "5.8 s", "1.8x", "2.7x"]},
    {"cells": ["Full Newton, single", "34.7 s", "19.4 s", "11.9 s", "1.8x", "2.9x"]},
    {"cells": ["Desktop Xeon w7-2495X, double (BFGS / Newton)", "113.1 / 276.7 s", "", "", "", ""], "italic": True},
], W)
doc.add_paragraph("Per factorization", style="Heading 1")
para("The repeated cost in a nonlinear run: (full Newton − BFGS) / 20 extra factorizations. CPU: 64 threads; GPU host cores in Caveats.")
table(["48³", "EPYC 9755", "A800", "H200", "A800 vs CPU", "H200 vs CPU"], [
    {"cells": ["Double", "1.50 s", "0.62 s", "0.35 s", "2.4x", "4.3x"]},
    {"cells": ["Single", "0.88 s", "0.53 s", "0.31 s", "1.7x", "2.9x"]},
], W)
doc.add_paragraph("Key points", style="Heading 1")
bullet("A data-center GPU is 2.5–4.3x faster than the best CPU node in double precision ",
       "(against a whole 128-core EPYC 9755), with the same answer: about 2.5x on the A800 and 4.0–4.3x on the H200. "
       "Against our workstation CPU, the A800 is about 12x faster and the H200 about 18–21x.")
bullet("The CPU side is stronger than we thought. ",
       "FEBio's solver keeps scaling to about 64 threads on the EPYC 9755, unlike the roughly 8-thread plateau on our desktop. "
       "The 9755 is 4.6–4.9x faster than the desktop. The GPU has to beat a strong server CPU, not a workstation.")
bullet("On data-center GPUs, double precision costs little: ",
       "single precision is only about 10% faster on the A800 and the H200, so FP64 is the right default there. On workstation GPUs with weak "
       "FP64 (our A4500), single precision is essential, so recommendations will differ by GPU class.")
bullet("FEBio-Warp main also beats the best CPU: ",
       "14.2 s BFGS and 34.6 s full Newton on the A800 (1.6–1.7x), and 8.4 s and 19.1 s on the H200 (2.9x). It's still about "
       "1.4–1.5x slower than FEBio GPU, because it uses the general (LU) matrix type rather than the symmetric one.")
doc.add_paragraph("Caveats", style="Heading 1")
bullet("One test problem: ", "a neo-Hookean cube with no contact.")
bullet("Host CPU: ", "the A800 job had 16 host cores and the H200 job 14 (the node's limit per GPU). cuDSS reordering runs on the host, so a faster or larger host might help.")
bullet("Availability: ", "the A800 is in the preemptible partition, and the H200 (spartacus-12, general-gpu) is usually booked about a day ahead.")
p = para("Builds: FEBio cuda a42d64dbd, MKL 2024.2; FEBioCUDA 5ec98c7 (local Linux patch); CUDA 12.6.3; cuDSS 0.8.0.",
         italic=True, size=9, color="555555"); p.paragraph_format.space_before = Pt(4)
doc.save(sys.argv[1]); print("written")
