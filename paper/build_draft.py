from pathlib import Path
import difflib
import re
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'original_report.tex'
original = SOURCE.read_text()
start = original.index('\\section{Results}')
end = original.index('\\section{Conclusion')
old_results = original[start:end]
cloud_start = old_results.index('In parallel, on Google Cloud')
table_start = old_results.index('\\begin{table}')
table_end = old_results.index('\\end{table}', table_start) + len('\\end{table}')
original_table = old_results[table_start:table_end]
judge = old_results[:cloud_start]
judge += (ROOT / 'cloud_reward_replacement.tex').read_text() + '\n'
judge += original_table + '\n\n'
judge += '\\paragraph{Effect of data scale and model capacity.}\n'
judge += (ROOT / 'capacity_analysis.tex').read_text() + '\n'
results = judge + '\n'.join((ROOT / n).read_text() for n in [
    'synthetic_analysis.tex', 'subspace_analysis.tex', 'training_issues.tex']) + '\n\n'
revised = original[:start] + results + original[end:]
(ROOT / 'results_sections.tex').write_text(results)
(ROOT / 'report_revised.tex').write_text(revised)
(ROOT / 'report_changes.diff').write_text(''.join(difflib.unified_diff(
    original.splitlines(True), revised.splitlines(True),
    fromfile='original_pasted_report.tex', tofile='report_revised.tex')))
assert revised[:start] == original[:start]
assert revised[revised.index('\\section{Conclusion'):] == original[end:]
assert original_table in revised
assert original_table == revised[revised.index('\\begin{table}'):revised.index('\\end{table}') + len('\\end{table}')]
assert old_results[:cloud_start] == results[:cloud_start]
synthetic = (ROOT / 'synthetic_analysis.tex').read_text()
table_block = synthetic[synthetic.index('\\begin{table}'):synthetic.index('\\end{table}')+len('\\end{table}')]
assert table_block.strip() == (ROOT / 'synthetic_ablation_table.tex').read_text().strip()
# Existing numeric OT cells remain intact when the DPO columns are added.
def table_numeric_rows(text):
    result=[]
    for line in text.splitlines():
        cells=[c.strip() for c in line.split('&')]
        if len(cells) in (4,5,6) and re.fullmatch(r"[0-9]+\.[0-9]+",cells[1]):
            result.append((cells[1],cells[2],cells[-1]))
    return result
assert table_numeric_rows(table_block) == table_numeric_rows((ROOT/'evidence/original_synthetic_ablation_table.tex').read_text())
(ROOT / 'preservation_check.json').write_text(json.dumps({
    'before_results_unchanged': True,
    'after_results_unchanged': True,
    'judge_intro_and_clip_head_description_unchanged': True,
    'entire_reward_model_table_and_caption_unchanged': True,
    'synthetic_table_values_unchanged': True,
    'synthetic_existing_ot_cells_unchanged': True,
    'synthetic_dpo_columns': [8000],
    'image_diffusion_performance_results_added': False,
}, indent=2) + '\n')

# The supplied 2026 style and complete bibliography were not attached.
# Preview uses the available 2025 style without changing the integrated source.
# Author-year labels correspond to the verified entries in analysis_references.bib.
cites = [
    ('radford2021clip','2021','Radford et~al.'),
    ('kirstain2023pickapic','2023','Kirstain et~al.'),
    ('tschannen2025siglip','2025','Tschannen et~al.'),
    ('constantine2014active','2014','Constantine et~al.'),
    ('patashnik2021styleclip','2021','Patashnik et~al.'),
    ('ma2025hpsv3','2025','Ma et~al.'),
    ('wallace2024diffusion','2024','Wallace et~al.'),
]
preamble = r'''\documentclass{article}
\usepackage[preprint,nonatbib]{neurips_2025}
\usepackage[T1]{fontenc}
\usepackage{graphicx,amsmath,amssymb,booktabs}
\begin{document}
\setcounter{section}{3}
\makeatletter
'''
for i,(key,year,author) in enumerate(cites,1):
    preamble += '\\expandafter\\def\\csname previewcite@' + key + '\\endcsname{' + author + ', ' + year + '}\n'
preamble += '\\newcommand{\\citep}[1]{[\\csname previewcite@#1\\endcsname]}\n\\makeatother\n'
preview_results = results
(ROOT / 'analysis_preview.tex').write_text(preamble + preview_results + '\n\\end{document}\n')
requested = '\n'.join((ROOT / n).read_text() for n in [
    'synthetic_analysis.tex', 'subspace_analysis.tex', 'training_issues.tex'])
(ROOT / 'requested_sections.tex').write_text(preamble +
    '\\setcounter{section}{4}\n\\setcounter{subsection}{1}\n\\setcounter{table}{1}\n' +
    requested + '\n\\end{document}\n')
print('Wrote integrated draft and standalone Results section.')
print('Approximate Results source words:', len(re.sub(r'%[^\n]*', '', results).split()))
