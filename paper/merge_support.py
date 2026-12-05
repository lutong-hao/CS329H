from pathlib import Path
ROOT=Path(__file__).resolve().parent
# Append the new working figure while preserving the existing three review pages.
from pypdf import PdfReader,PdfWriter
support=ROOT/'supporting_analysis.pdf'
previous=PdfReader(support);assert len(previous.pages) in (3,4,5)
writer=PdfWriter()
for page in previous.pages[:3]:writer.add_page(page)
writer.add_page(PdfReader(ROOT/'plots/dpo_ablation_support.pdf').pages[0])
writer.add_page(PdfReader(ROOT/'plots/concept_basis_support.pdf').pages[0])
temporary=ROOT/'supporting_analysis.tmp.pdf'
with temporary.open('wb') as stream:writer.write(stream)
temporary.replace(support)

