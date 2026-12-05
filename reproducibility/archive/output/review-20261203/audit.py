import json,gzip,hashlib,math,collections
from pathlib import Path
import numpy as np
root=Path('/Users/gabrielvisotsky/CS329H/review-training-20261203/results/public1k-debug-2026-12-03')
out=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
def rows(p):
    with gzip.open(p,'rt') if p.suffix=='.gz' else p.open() as f:return [json.loads(l) for l in f if l.strip()]
def ci(a):
    a=np.asarray(a,dtype=float);rng=np.random.default_rng(329)
    return {'mean':float(a.mean()),'ci95':np.quantile(a[rng.integers(0,len(a),(2000,len(a)))].mean(1),[.025,.975]).tolist()}
def stats(a):
    a=np.asarray(a,dtype=float);return dict(zip(['min','median','p95','max'],np.quantile(a,[0,.5,.95,1]).tolist()),mean=float(a.mean()))
def nonfinite(x):
    if isinstance(x,dict):return sum(nonfinite(v) for v in x.values())
    if isinstance(x,list):return sum(nonfinite(v) for v in x)
    return int(isinstance(x,float) and not math.isfinite(x))
m=read(root/'manifest.json');errors=[]
for item in m['files']:
    p=root/item['path'];b=p.read_bytes()
    if len(b)!=item['public_bytes'] or hashlib.sha256(b).hexdigest()!=item['public_sha256']:errors.append(item['path'])
result={'reviewed_commit':'5708a4eb3b0a6b17a9ac2e56e2b719e4eb050be9','manifest_files':len(m['files']),'hash_errors':errors,'runs':{}}
bank=rows(next(root.glob('*inputs*/data/comparisons.jsonl.gz')))
train=[r for r in bank if r['split']=='train']; held=[r for r in bank if r['split']=='heldout']
result['data']={'train_prompts':len(train),'heldout_prompts':len(held),'prompt_overlap':len({r['prompt_key'] for r in train}&{r['prompt_key'] for r in held})}
for k in ['uids','decoded_hashes','image_sha256']:
    a=[v for r in train for v in r[k]];b=[v for r in held for v in r[k]]
    result['data'][k]={'train_total':len(a),'heldout_total':len(b),'train_duplicates':len(a)-len(set(a)),'cross_split_overlap':len(set(a)&set(b))}
for p in sorted(root.glob('*/train.jsonl')):
    rr=rows(p);cfg=read(p.parent/'train-config.json');ids=[i for r in rr for i in r['prompt_ids']]
    z={'updates':len(rr),'consecutive_steps':[r['step'] for r in rr]==list(range(1,len(rr)+1)),
       'nonfinite_values':nonfinite(rr),'unique_prompts':len(set(ids)),'prompt_draws':len(ids),
       'all_prompts_training':all(i in {r['prompt_id'] for r in train} for i in ids),
       'four_distinct_prompts_each_update':all(len(r['prompt_ids'])==len(set(r['prompt_ids']))==4 for r in rr),
       'grad_norm':stats([r['grad_norm'] for r in rr]),'clipped_fraction':float(np.mean([r['grad_norm']>cfg['max_grad_norm'] for r in rr])),
       'seconds_per_update':stats([r['step_seconds'] for r in rr]),'logged_training_hours':sum(r['step_seconds'] for r in rr)/3600,
       'max_peak_cuda_gib':max(r['peak_cuda_gib'] for r in rr)}
    if 'transport' in rr[0]:
        z['loss_identity_max_error']=max(abs(r['loss']-r['transport']-cfg['preservation_weight']*r['preservation']) for r in rr)
        z['student_teacher_counts_match']=all(c['student']==c['teacher']==len(bank[i]['images']) for r in rr for i,c in zip(r['prompt_ids'],r['ot_sample_counts']))
        z['total_student_training_samples']=sum(c['student'] for r in rr for c in r['ot_sample_counts'])
        z['last50']={k:float(np.mean([r[k] for r in rr[-50:]])) for k in ['transport','preservation','loss','pickscore_gain','grad_norm']}
    else:z['last50']={k:float(np.mean([r[k] for r in rr[-50:]])) for k in ['loss','logit','implicit_accuracy']}
    result['runs'][p.parent.name]=z
final=next(root.glob('public1k64-pres1e-2-*/evaluation-report.json'));fr=rows(final.parent/'evaluation.jsonl.gz');report=read(final)
result['evaluation_reproduction_max_error']=max(abs(ci([r[k] for r in fr])['mean']-v['mean']) for k,v in report['metrics'].items())
result['evaluation_ci_reproduction_max_error']=max(float(np.max(np.abs(np.array(ci([r[k] for r in fr])['ci95'])-v['ci95']))) for k,v in report['metrics'].items())
result['heldout']={'prompts':len(fr),'samples_per_prompt':sorted(set(len(r['samples']) for r in fr)),
 'reward_gap_fraction_closed':report['metrics']['pickscore_gain']['mean']/(report['metrics']['teacher_pickscore']['mean']-report['metrics']['original_pickscore']['mean']),
 'transport_fraction_reduced':report['metrics']['transport_improvement']['mean']/report['metrics']['original_transport']['mean'],
 'transport_improved_prompts':sum(r['transport_improvement']>0 for r in fr),
 'transport_improved_reward_worse_prompts':sum(r['transport_improvement']>0 and r['pickscore_gain']<0 for r in fr),
 'outside_fraction_of_feature_drift':sum(r['preservation_squared'] for r in fr)/sum(r['preservation_squared']+r['projected_drift_squared'] for r in fr),
 'pixel_mse':stats([s['pixel_mse'] for r in fr for s in r['samples']])}
result['heldout']['reported_metrics'] = report['metrics']
# Apply the training objective formula to the held-out evaluation batches.
# These batches contain four students, not the 17-32 used during training.
weight = read(final.parent/'train-config.json')['preservation_weight']
result['heldout']['combined_objective'] = {
    'preservation_weight': weight,
    'original': float(np.mean([r['original_transport'] for r in fr])),
    'adapted': float(np.mean([r['original_transport'] - r['transport_improvement']
                             + weight*r['preservation_squared'] for r in fr])),
    'adapted_minus_original': ci([-r['transport_improvement']
                                  + weight*r['preservation_squared'] for r in fr]),
    'scope': 'Held-out four-student batches, not a fixed training-batch descent test',
}
early=rows(next(root.glob('public1k64-pres1e-2-*-benchmark-evaluation/checkpoint-000010/evaluation.jsonl.gz')))
assert [r['prompt_id'] for r in early]==[r['prompt_id'] for r in fr]
result['step250_minus_step10']={k:ci([a[k]-b[k] for a,b in zip(fr,early)]) for k in ['pickscore_gain','preservation_squared','transport_improvement']}
result['step250_minus_step10']['original_score_max_difference']=max(abs(a['original_pickscore']-b['original_pickscore']) for a,b in zip(fr,early))
g=read(next(root.glob('*inputs*/geometry-report.json')))
result['geometry']={k:g[k] for k in ['retained_energy','heldout_retained_energy','rank','train_gradients']}
result['geometry']['conditional']={s:{k:v for k,v in g['conditional_geometry'][s].items() if k!='mean_eigenvalues'} for s in ['train','heldout']}
# Descriptive correlation computed separately within each prompt and pair type.
calib=collections.defaultdict(list)
for r in fr:
    groups=collections.defaultdict(list)
    for p in r['local_metric_reward_check']['records']:
        kind='-'.join(sorted([p['left_label'].rsplit('-',1)[0],p['right_label'].rsplit('-',1)[0]]));groups[kind].append(p)
    for k,pp in groups.items():
        x=np.array([v['quadratic_metric'] for v in pp]);y=np.array([v['squared_reward_difference'] for v in pp])
        if x.std()>0 and y.std()>0:calib[k].append(float(np.corrcoef(x,y)[0,1]))
result['metric_reward_correlations_by_pair_type']={k:stats(v) for k,v in calib.items()}
(out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
