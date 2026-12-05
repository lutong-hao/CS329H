"""Summarize verified remote endpoints without fitting or running any model."""
from pathlib import Path
import csv,itertools,json
import numpy as np
import os
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('SYNTHETIC_FIDELITY_OUTPUT', str(REPO/'output/synthetic-fidelity-20261205')))
ROOT.mkdir(parents=True, exist_ok=True)
OLD=REPO/'paper/evidence/dpo_ablation/original-ot-results.json'
old=json.loads(OLD.read_text())['rows']
new=json.loads((ROOT/'remote/metrics.json').read_text());assert new['status']=='completed' and len(new['rows'])==304
methods=['preference','projected_isotropic']
bootstrap_indices=np.array(list(itertools.product(range(4),repeat=4)))
def summary(x):
 x=np.array(x);boot=x[bootstrap_indices].mean(axis=1);mu=float(boot.mean());hw=float(1.96*boot.std(ddof=0))
 return dict(mean=mu,ci95_normal=[mu-hw,mu+hw],min=float(x.min()),max=float(x.max()),positive_seeds=int((x>0).sum()),per_seed=x.tolist(),note='Exact enumeration of the empirical four-seed bootstrap; symmetric normal approximation, exploratory with only four seeds.')
def interp(rows,cap,axis,metric,frontier=False):
 rows=sorted(rows,key=lambda r:(axis(r),-metric(r)))
 # Identical x values retain the maximum reward; record any actual filtering.
 unique=[]
 for r in rows:
  if not unique or axis(r)!=axis(unique[-1]):unique.append(r)
 rows=unique
 if frontier:
  kept=[];best=-np.inf
  for r in rows:
   if metric(r)>best:kept.append(r);best=metric(r)
  rows=kept
 if not axis(rows[0])<=cap<=axis(rows[-1]):return None
 j=next((i for i,r in enumerate(rows) if axis(r)>=cap),len(rows)-1);a,b=rows[max(j-1,0)],rows[j]
 weight=(cap-axis(a))/(axis(b)-axis(a)) if axis(b)>axis(a) else 0.
 value=(1-weight)*metric(a)+weight*metric(b)
 return dict(value=value,low_error=axis(a),high_error=axis(b),low_lambda=a['spec']['lambda'],high_lambda=b['spec']['lambda'],weight=weight)
matched=[];sensitivity=[];flat=[];all_refs=[]
for styles in [3,8]:
 world=f'styles{styles}_rank8'
 for source in ['learned_teacher','exact_target']:
  rows=[r for r in (old if source=='learned_teacher' else new['rows']) if r['world']==world and (source!='learned_teacher' or r['condition']=='learned')]
  per=[];own=[];env=[]
  for seed in range(4):
   common=json.loads((ROOT/f'remote/{world}/seed{seed}/common-normalization.json').read_text())
   audit=json.loads((ROOT/f'remote/{world}/seed{seed}/oracle-audit.json').read_text())
   assert json.loads((ROOT/f'remote/{world}/seed{seed}/verification.json').read_text())['endpoints_recomputed']==38
   if source=='learned_teacher':all_refs.append(dict(world=world,seed=seed,**common,oracle_teacher_reward=audit['sampled_teacher_test_reward'],oracle_preservation_denominator=audit['oracle_preservation_denominator']))
   values=[];other=[];envelope=[]
   for method in methods:
    rr=[r for r in rows if r['seed']==seed and r['spec']['method']==method];assert len(rr)==19
    axis=lambda r:r['test']['original_other_sw2_squared']/common['preservation_denominator']
    metric=lambda r:r['test']['true_utility']
    v=interp(rr,.1,axis,metric)
    assert v is not None,(world,source,seed,method,'target not bracketed')
    v.update(seed=seed,method=method,reward=v['value'],preservation_raw=.1*common['preservation_denominator'],gap_percent=100*(v['value']-common['original_reward'])/common['reward_gap'])
    values.append(v)
    own_cap=.1*audit['oracle_preservation_denominator']/common['preservation_denominator']
    other.append(interp(rr,own_cap,axis,metric))
    envelope.append(interp(rr,.1,axis,metric,True))
    for r in rr:
     flat.append(dict(world=world,source=source,seed=seed,method=method,penalty=r['spec']['lambda'],reward=metric(r),preservation_raw=r['test']['original_other_sw2_squared'],common_error=axis(r),common_gap_percent=100*(metric(r)-common['original_reward'])/common['reward_gap']))
   per.append(values);own.append(other);env.append(envelope)
  result=dict(world=world,teacher_source=source,common_target=.1,per_seed=per,
    preference_reward=summary([v[0]['reward'] for v in per]),isotropic_reward=summary([v[1]['reward'] for v in per]),
    preference_percent=summary([v[0]['gap_percent'] for v in per]),isotropic_percent=summary([v[1]['gap_percent'] for v in per]),
    gain_pp=summary([v[0]['gap_percent']-v[1]['gap_percent'] for v in per]),raw_reward_gain=summary([v[0]['reward']-v[1]['reward'] for v in per]),
    mean_preservation_raw=float(np.mean([v[0]['preservation_raw'] for v in per])))
  matched.append(result)
  sensitivity.append(dict(world=world,teacher_source=source,oracle_error_target=.1,oracle_normalization_brackets=own,nondominated_common_brackets=env))
prior=json.loads((REPO/'paper/evidence/synthetic_seed_analysis.json').read_text())
for row in matched:
 if row['teacher_source']=='learned_teacher':
  expected=next(x for x in prior['conditions'] if x['world']==row['world'] and x['condition']=='learned')
  np.testing.assert_allclose(row['gain_pp']['per_seed'],expected['paired_gain_pp'],rtol=0,atol=1e-8)
intervention=[]
for world in ['styles3_rank8','styles8_rank8']:
 a,b=[next(x for x in matched if x['world']==world and x['teacher_source']==source) for source in ['learned_teacher','exact_target']]
 intervention.append(dict(world=world,change_in_gain_pp=summary(np.array(b['gain_pp']['per_seed'])-a['gain_pp']['per_seed'])))
with (ROOT/'paired_raw_endpoints.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
result=dict(status='verified',common_normalization='Original learned-teacher denominators per world and seed, held fixed for both target sources.',
            matched=matched,intervention=intervention,sensitivity=sensitivity,references=all_refs,
            limitations=['Frozen learned geometry isolates teacher samples; this does not test refitting geometry for the oracle teacher.',
                         'Four seeds; conditional on the archived generators/reward and one finite oracle bank per seed.',
                         'Test-curve interpolation is descriptive, not a validation-selected or explicitly trained interpolated model.',
                         'Passing coarse gates does not prove distributional equality; the exact oracle sampler follows the specified population by construction.'])
(ROOT/'oracle_summary.json').write_text(json.dumps(result,indent=2)+'\n')
for r in matched:print(r['world'],r['teacher_source'],'ours',r['preference_percent']['mean'],'iso',r['isotropic_percent']['mean'],'gain',r['gain_pp']['mean'],'range',r['gain_pp']['min'],r['gain_pp']['max'])
