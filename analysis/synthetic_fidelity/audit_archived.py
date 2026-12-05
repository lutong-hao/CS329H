"""Audit saved JSON only; no model training or model execution."""
from pathlib import Path
import csv,json,statistics
import os
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('SYNTHETIC_FIDELITY_OUTPUT', str(REPO/'output/synthetic-fidelity-20261205')))
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE=REPO/'paper/evidence/dpo_ablation/original-ot-results.json'
d=json.loads(SOURCE.read_text()); gates=json.loads((REPO/'configs/cloud_64d_continue.json').read_text())['generator_gate']
rows=[]
for source,ready in sorted(d['readiness'].items()):
 world,seed,_=source.split('/')
 for kind in ['teacher','student']:
  r=ready[kind]
  fails=[]
  if r['style_tv']>gates['max_style_tv']:fails.append('style frequency TV')
  if not gates['content_variance_ratio'][0]<=r['content_variance_ratio']<=gates['content_variance_ratio'][1]:fails.append('content variance ratio')
  if r['style_distance_ratio']>gates['max_style_distance_ratio']:fails.append('style distance ratio')
  assert r['passed']==(not fails)
  M=int(world.split('_')[0][6:]);pi=([1/M]*M if kind=='teacher' else [.8]+[.2/(M-1)]*(M-1))
  target_tv=.5*sum(abs(a-b) for a,b in zip(r['population_sample']['style_frequencies'],pi))
  observable_tv=.5*sum(abs(a-b) for a,b in zip(r['generated']['style_frequencies'],r['population_sample']['style_frequencies']))
  rows.append(dict(world=world,seed=int(seed[4:]),generator=kind,passed=r['passed'],failed_gates='; '.join(fails),
    exact_sample_style_tv_to_latent=target_tv,observable_style_tv=observable_tv,exact_sample_fails_frequency_gate=target_tv>gates['max_style_tv'],
    **{k:r[k] for k in ['style_tv','content_variance_ratio','style_distance_ratio']},
    reward=r['generated']['true_utility'],target_reward=r['population_sample']['true_utility'],
    style_distance=r['generated']['style_distance_to_catalog'],target_style_distance=r['population_sample']['style_distance_to_catalog'],
    content_distance=r['generated']['content_distance_to_catalog'],target_content_distance=r['population_sample']['content_distance_to_catalog'],
    content_variance=r['generated']['content_variance'],target_content_variance=r['population_sample']['content_variance'],
    utility_gap=ready['teacher_utility_gap'],joint_pass=ready['passed']))
summary=[]
for world in sorted({r['world'] for r in rows}):
 rr=[r for r in rows if r['world']==world]
 s=dict(world=world,teacher_pass=sum(r['passed'] for r in rr if r['generator']=='teacher'),student_pass=sum(r['passed'] for r in rr if r['generator']=='student'),joint_pass=sum(r['joint_pass'] for r in rr)//2,seeds=4)
 for kind in ['teacher','student']:
  rrr=[r for r in rr if r['generator']==kind]
  s[kind]={k:dict(min=min(r[k] for r in rrr),max=max(r[k] for r in rrr),mean=statistics.mean(r[k] for r in rrr)) for k in ['style_tv','content_variance_ratio','style_distance_ratio','reward','target_reward','content_distance','target_content_distance','exact_sample_style_tv_to_latent','observable_style_tv']}
 summary.append(s)
endpoints=[]
for r in d['rows']:
 t=r['test']
 endpoints.append(dict(world=r['world'],seed=r['seed'],condition=r['condition'],method=r['spec']['method'],penalty=r['spec']['lambda'],updates=r['step'],reward=t['true_utility'],preservation_raw=t['original_other_sw2_squared'],normalized_preservation=t['normalized_preservation_error'],gap_closed=t['teacher_gap_closed']))
for name,rs in [('gate_components.csv',rows),('archived_raw_endpoints.csv',endpoints)]:
 with (ROOT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
(ROOT/'archived_gate_audit.json').write_text(json.dumps(dict(gates=gates,summary=summary,per_seed=rows,source=str(SOURCE),all_seeds_retained=True,note='These are coarse diagnostic gates, not a test of equality to the full target distribution. Content catalog error and utility shortfall are reported but are not thresholded by the archived gate.'),indent=2)+'\n')
for s in summary: print(s['world'],s['teacher_pass'],s['student_pass'],s['joint_pass'],'teacher style ratio',s['teacher']['style_distance_ratio'])
