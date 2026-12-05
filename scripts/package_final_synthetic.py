"""Assemble independent vector pages, verify records, and package final results."""
from pathlib import Path
import json,zipfile,hashlib
from PyPDF2 import PdfMerger,PdfReader
root=Path(__file__).resolve().parents[1];out=root/'output/synthetic-final'
report=root/'output/pdf/synthetic_ablation_final_report.pdf'
# Independent pages avoid shared font-resource rendering issues in older matplotlib.
merger=PdfMerger()
for p in sorted(out.glob('0*.pdf')):merger.append(str(p))
merger.write(str(report));merger.close()
assert len(PdfReader(str(report)).pages)==8
assert len(PdfReader(str(out/'seed_frontiers_appendix.pdf')).pages)==12
src=root/'output/style-reward-rank64-20261128/final-results.json'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((out/'audit.json').read_text())['sha256']
readme=out/'README.txt'
t=readme.read_text()
if 'package_final_synthetic.py' not in t:t+='\nAfter plotting, run: python3 scripts/package_final_synthetic.py (requires PyPDF2).\n'
readme.write_text(t)
paths=list(out.glob('*.json'))+list(out.glob('*.png'))+list(out.glob('*.pdf'))+[readme,report,root/'scripts/report_final_synthetic.py',root/'scripts/package_final_synthetic.py',root/'scripts/analyze_final_synthetic.py',root/'configs/style_reward_rank64.json',root/'configs/cloud_64d_continue.json',src]
with zipfile.ZipFile(out/'synthetic_final_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in paths:z.write(p,p.relative_to(root))
 z.writestr('START_HERE.txt','Open output/pdf/synthetic_ablation_final_report.pdf.\nPer-seed appendix, standalone vector figures, PNG previews and JSON summaries: output/synthetic-final/.\nOriginal 1,824 endpoint metrics: output/style-reward-rank64-20261128/final-results.json.\nRebuild: run scripts/report_final_synthetic.py with NumPy/matplotlib, then scripts/package_final_synthetic.py with PyPDF2.\n')
with zipfile.ZipFile(out/'synthetic_final_results.zip') as z:assert z.testzip() is None
print('Verified: 8-page report, 12-page appendix, source hash, intact bundle:',out/'synthetic_final_results.zip')
