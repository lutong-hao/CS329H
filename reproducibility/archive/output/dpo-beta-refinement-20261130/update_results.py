"""Audit final beta refinement and update matched historical mean-point exports."""
import json,hashlib,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
raw=json.loads((P/'metrics.json').read_text());status=json.loads((P/'status.json').read_text());plan=json.loads((P/'protocol.json').read_text())
assert status['status']=='finished' and status['completed']==status['total']==24
expected={(s,b) for s in plan['seeds'] for b in plan['betas']}
assert {(x['seed'],x['spec']['beta']) for x in raw}==expected and len(raw)==len(expected)
assert all(x['step']==8000 and x['spec']['lr']==.0003 and x['spec']['method']=='dpo' for x in raw)
assert all(math.isfinite(x['test'][k]) for x in raw for k in ['teacher_gap_closed','normalized_preservation_error'])
old=json.loads((P/'historical-means.json').read_text());summary=[]
for beta in plan['betas']:
 rr=sorted((x for x in raw if x['spec']['beta']==beta),key=lambda x:x['seed'])
 e=np.array([x['test']['normalized_preservation_error'] for x in rr]);g=np.array([100*x['test']['teacher_gap_closed'] for x in rr])
 row=dict(method='dpo',lr=.0003,step=8000,parameter=beta,style_error=float(e.mean()),reward_pct=float(g.mean()),style_sd=float(e.std(ddof=1)),reward_pct_sd=float(g.std(ddof=1)),n_seeds=4)
 prior=[x for x in old if (x['method'],x['lr'],x['step'],x['parameter'])==('dpo',.0003,8000,beta)]
 if prior:
  assert len(prior)==1
  for key in ['style_error','reward_pct']:assert abs(prior[0][key]-row[key])<1e-9,(beta,key)
 summary.append(row)
updated=[x for x in old if not (x['method']=='dpo' and x['lr']==.0003 and x['step']==8000 and x['parameter'] in plan['betas'])]+summary
(P/'updated-means.json').write_text(json.dumps(updated,indent=2)+'\n')
(P/'beta-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(P/'audit.json').write_text(json.dumps(dict(runs=24,new_runs=12,reused_runs=12,source_sha256=hashlib.sha256((P/'metrics.json').read_bytes()).hexdigest(),checks='Complete grid; 8000 steps; fixed LR; finite metrics; reused beta10/30/100 exactly match historical means',elapsed_seconds=status['elapsed_seconds']),indent=2)+'\n')
tex=r'''\begin{table}[t]
\centering
\caption{DPO beta refinement: four-seed means after 8,000 updates at learning rate $3\times10^{-4}$. Higher gap closure and lower preservation error are better. All utilities use the clean synthetic reward; values above 100\% exceed the teacher's mean utility.}
\label{tab:dpo-refinement}
\begin{tabular}{rrr}
\toprule
DPO $\beta$ & Teacher utility gap closed (\%) & Preservation error \\
\midrule
'''
for x in summary:tex+=f"{x['parameter']:g} & {x['reward_pct']:.1f} & {x['style_error']:.3f} \\\\\n"
tex+='\\bottomrule\n\\end{tabular}\n\\end{table}\n';(P/'dpo_results_table.tex').write_text(tex)
for x in summary:print(x['parameter'],round(x['reward_pct'],3),round(x['style_error'],5))
print('Elapsed minutes:',status['elapsed_seconds']/60)
