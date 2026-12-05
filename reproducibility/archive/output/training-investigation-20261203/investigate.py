"""CPU analysis of published observations; never reconstructs generator weights.

Metric coordinates are recovered by classical MDS from the complete recorded
pairwise quadratic distances. They are sufficient for the original OT cost,
but do not recover pixels, pooled features, LoRA gradients, or nonlinear scores.
"""
from pathlib import Path
import gzip, json, hashlib, sys, math
import numpy as np
import torch
from geomloss import SamplesLoss

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'review-training-20261203/results/public1k-debug-2026-12-03'

def read_rows(path):
    with gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def summary(values):
    a = np.asarray(values, float)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                min=float(a.min()), max=float(a.max()), p95=float(np.quantile(a, .95)))

def ci(values):
    a = np.asarray(values, float)
    rng = np.random.default_rng(329)
    means = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
    return dict(mean=float(a.mean()), ci95=np.quantile(means, [.025, .975]).tolist())

def recover(row):
    n = row['local_metric_reward_check']['samples']
    d2 = np.zeros((n, n)); labels = {}; scores = np.full(n, np.nan); scores[0] = 0
    pairs = row['local_metric_reward_check']['records']
    assert len(pairs) == n*(n-1)//2
    for p in pairs:
        i,j = p['left'],p['right']
        d2[i,j] = d2[j,i] = p['quadratic_metric']
        labels[i],labels[j] = p['left_label'],p['right_label']
        if i == 0: scores[j] = -p['reward_difference']
    assert np.isfinite(scores).all()
    center = np.eye(n)-np.ones((n,n))/n
    gram = -.5*center@d2@center
    ev,u = np.linalg.eigh(gram)
    keep = ev > max(ev.max()*1e-13, 1e-14)
    coords = u[:,keep]*np.sqrt(ev[keep])
    recon = ((coords[:,None]-coords[None,:])**2).sum(-1)
    order = {kind:sorted([i for i in range(n) if labels[i].startswith(kind+'-')],
                         key=lambda i:int(labels[i].split('-')[-1]))
             for kind in ('teacher','original','current')}
    # GeomLoss p=2 ground cost is 1/2 ||q_i-q_j||^2, hence sqrt(2/k).
    q = torch.tensor(coords*math.sqrt(2/row['local_metric_reward_check']['rank']),dtype=torch.float64)
    return q,order,scores,dict(max_distance_error=float(abs(recon-d2).max()),
                              negative_eigenvalue_min=float(ev.min()), rank=int(keep.sum()))

def main(limit=None):
    final = next(ROOT.glob('public1k64-pres1e-2-*/evaluation.jsonl.gz'))
    rows = read_rows(final)
    if limit: rows=rows[:limit]
    loss = SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=.8,debias=True,backend='tensorized')
    alphas=np.array([0,.0001,.001,.003,.01,.03,.1,.3,1.])
    records=[]; curves=[]
    for ix,row in enumerate(rows):
        q,ids,scores,reconstruction=recover(row)
        teacher=q[ids['teacher']]; original=q[ids['original']]; current=q[ids['current']]
        delta=current-original
        leaf=original.clone().requires_grad_(True)
        t0=loss(leaf,teacher); grad=torch.autograd.grad(t0,leaf)[0]
        t1=loss(current,teacher)
        mean_gradient=(original.mean(0)-teacher.mean(0))[None].expand_as(original)/len(original)
        d0=float((grad*delta).sum())
        line=[float(loss(original+a*delta,teacher)) for a in alphas]
        combined=np.array(line)+.01*row['preservation_squared']*alphas**2
        mean0=float(.5*(original.mean(0)-teacher.mean(0)).square().sum())
        mean1=float(.5*(current.mean(0)-teacher.mean(0)).square().sum())
        # Loss decomposition into exactly computable barycenter term plus remainder.
        # Remainder is descriptive; positivity depends on numerical Sinkhorn accuracy.
        spread= float(torch.pdist(teacher).square().mean()/2)
        r=dict(prompt_id=row['prompt_id'],reconstruction=reconstruction,
               original_ot=float(t0.detach()),adapted_ot=float(t1),
               original_reproduction_error=float(t0.detach())-row['original_transport'],
               adapted_reproduction_error=float(t1)-row['adapted_transport'],
               original_mean_term=mean0,adapted_mean_term=mean1,
               teacher_within_pair_cost=spread,
               transport_slope_along_actual_feature_change_at_original=d0,
               descent_cosine=float(-(grad*delta).sum()/(grad.norm()*delta.norm()).clamp_min(1e-30)),
               cosine_ot_vs_mean_gradient=float(torch.nn.functional.cosine_similarity(grad.flatten(),mean_gradient.flatten(),dim=0)),
               relative_ot_vs_mean_gradient_error=float((grad-mean_gradient).norm()/grad.norm()),
               metric_displacement=float(delta.square().sum()),
               actual_pickscore_gain=row['pickscore_gain'],preservation=row['preservation_squared'],
               line_transport=line,line_combined=combined.tolist())
        records.append(r);curves.append(combined)
        if (ix+1)%25==0: print(f'reconstructed {ix+1}/{len(rows)} prompts',flush=True)
    avg=np.array(curves).mean(0)
    a0=np.array([r['transport_slope_along_actual_feature_change_at_original'] for r in records])
    errors=[abs(r[k]) for r in records for k in ['original_reproduction_error','adapted_reproduction_error']]
    result=dict(source=str(final),sha256=hashlib.sha256(final.read_bytes()).hexdigest(),prompts=len(rows),
                caveat='Straight lines in feature coordinates, not LoRA-weight interpolation or regenerated images.',
                reconstruction_error=summary([r['reconstruction']['max_distance_error'] for r in records]),
                ot_reproduction_absolute_error=summary(errors),
                mean_only_fraction_original=sum(r['original_mean_term'] for r in records)/sum(r['original_ot'] for r in records),
                mean_only_fraction_adapted=sum(r['adapted_mean_term'] for r in records)/sum(r['adapted_ot'] for r in records),
                mean_term_fraction_of_improvement=sum(r['original_mean_term']-r['adapted_mean_term'] for r in records)/sum(r['original_ot']-r['adapted_ot'] for r in records),
                mean_teacher_within_cost=float(np.mean([r['teacher_within_pair_cost'] for r in records])),
                epsilon=.05,transport_slope_at_original=ci(a0),
                fraction_initially_descending=float(np.mean(a0<0)),
                descent_cosine=summary([r['descent_cosine'] for r in records]),
                cosine_ot_vs_mean_gradient=summary([r['cosine_ot_vs_mean_gradient'] for r in records]),
                relative_ot_vs_mean_gradient_error=summary([r['relative_ot_vs_mean_gradient_error'] for r in records]),
                line_alphas=alphas.tolist(),mean_line_combined=avg.tolist(),
                best_grid_alpha=float(alphas[avg.argmin()]),
                mean_line_transport=np.mean([r['line_transport'] for r in records],axis=0).tolist(),
                records=records)
    gains=np.array([[s['adapted_pickscore']-s['original_pickscore'] for s in r['samples']] for r in rows])
    within=gains.var(1,ddof=1).mean(); between=max(0,gains.mean(1).var(ddof=1)-within/gains.shape[1])
    result['evaluation_noise']=dict(within_prompt_variance=float(within),between_prompt_variance_estimate=float(between),
        standard_error_by_samples={str(m):float(np.sqrt(between/len(rows)+within/(len(rows)*m))) for m in [4,8,16,32]},
        caveat='Method-of-moments random-effects estimate from four existing paired seeds; not a guarantee for future seeds.')
    early_paths={name:next(ROOT.glob(pattern)) for name,pattern in {
        'ot001':'public1k64-pres1e-2-*-benchmark-evaluation/checkpoint-000010/evaluation.jsonl.gz',
        'ot0005':'public1k64-pres5e-3-*-benchmark-evaluation/checkpoint-000010/evaluation.jsonl.gz',
        'dpo':'public1k64-dpo-*-benchmark-evaluation/checkpoint-000010/evaluation.jsonl.gz'}.items()}
    early={k:read_rows(p) for k,p in early_paths.items()}
    for k,rr in early.items():
        assert [r['prompt_id'] for r in rr]==[r['prompt_id'] for r in early['ot001']]
        assert max(abs(a['original_pickscore']-b['original_pickscore']) for a,b in zip(rr,early['ot001']))==0
    result['matched_step10_comparisons']={}
    for k in ['ot0005','dpo']:
        result['matched_step10_comparisons'][k+'_minus_ot001']={metric:ci([a[metric]-b[metric] for a,b in zip(early[k],early['ot001'])]) for metric in ['pickscore_gain','preservation_squared','transport_improvement']}
    path=HERE/('mds-smoke.json' if limit else 'mds-analysis.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else None)
