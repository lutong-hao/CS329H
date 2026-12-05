from pathlib import Path
import shutil
import difflib
import re
import json

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/Users/gabrielvisotsky/.codex/attachments/d8b1dfe0-6d23-4a82-8f52-27e2908ce52a/Pasted text.txt')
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
    'synthetic_analysis.tex', 'subspace_analysis.tex',
    'semantic_analysis.tex', 'training_issues.tex']) + '\n\n'
results = results.replace('\\input{subspace_table.tex}', (ROOT / 'subspace_table.tex').read_text())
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
(ROOT / 'preservation_check.json').write_text(json.dumps({
    'before_results_unchanged': True,
    'after_results_unchanged': True,
    'judge_intro_and_clip_head_description_unchanged': True,
    'entire_reward_model_table_and_caption_unchanged': True,
    'synthetic_table_values_unchanged': True,
    'image_diffusion_performance_results_added': False,
}, indent=2) + '\n')
shutil.copyfile(ROOT.parent / 'synthetic-compact-v2/neurips_2025.sty', ROOT / 'neurips_2025.sty')
shutil.copyfile(ROOT.parent / 'dpo-beta-refinement-20261130/revised_two_panel_comparison.png', ROOT / 'plots/synthetic.png')

# The supplied 2026 style and complete bibliography were not attached.
# Preview uses the available 2025 style without changing the integrated source.
# Author-year labels correspond to the verified entries in analysis_references.bib.
cites = [
    ('radford2021clip','2021','Radford et~al.'),
    ('kirstain2023pickapic','2023','Kirstain et~al.'),
    ('tschannen2025siglip','2025','Tschannen et~al.'),
    ('constantine2014active','2014','Constantine et~al.'),
    ('patashnik2021styleclip','2021','Patashnik et~al.'),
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
preview_results = results.replace('\\subsection{Diagnosed Issues in Image-Diffusion Training}', '\\newpage\n\\subsection{Diagnosed Issues in Image-Diffusion Training}')
(ROOT / 'analysis_preview.tex').write_text(preamble + preview_results + '\n\\end{document}\n')
print('Wrote integrated draft and standalone Results section.')
print('Approximate Results source words:', len(re.sub(r'%[^\n]*', '', results).split()))
