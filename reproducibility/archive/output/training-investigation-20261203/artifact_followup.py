"""CPU-only matched final-checkpoint analysis. No model/optimizer reconstruction."""
from pathlib import Path
import gzip
import hashlib
import itertools
import json
import math
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'gpu-diagnostics-20261203/code/results/dpo-final-2026-12-03'

def read(path):
    with gzip.open(path,'rt') as f:
        return [json.loads(line) for line in f]

def ci(x):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(329)
    means=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())

def summary(x):
    x=np.asarray(x,dtype=float)
    return dict(mean=float(x.mean()),median=float(np.median(x)),std=float(x.std(ddof=1)),
        p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9)))

def coordinates(row):
    n=row['local_metric_reward_check']['samples']
    ds=np.zeros((n,n)); labels={}; rewards=np.zeros(n)
    records=row['local_metric_reward_check']['records']
    assert len(records)==n*(n-1)//2
    for p in records:
        i,j=p['left'],p['right'];ds[i,j]=ds[j,i]=p['quadratic_metric']
        labels[i]=p['left_label'];labels[j]=p['right_label']
        if i==0:rewards[j]=-p['reward_difference']
    center=np.eye(n)-np.ones((n,n))/n
    eig,u=np.linalg.eigh(-.5*center@ds@center)
    keep=eig>max(eig.max()*1e-12,1e-14)
    q=u[:,keep]*np.sqrt(eig[keep])
    error=float(np.abs(((q[:,None]-q[None,:])**2).sum(-1)-ds).max())
    assert error<1e-6
    ids={kind:sorted([i for i in labels if labels[i].startswith(kind+'-')],
        key=lambda i:int(labels[i].split('-')[-1])) for kind in ('teacher','original','current')}
    return q,ids,rewards,error

def geometric(row):
    q,ids,r,error=coordinates(row)
    t,o,c=[q[ids[k]] for k in ('teacher','original','current')]
    delta=c-o; direction=t.mean(0)-o.mean(0);mean_delta=delta.mean(0)
    # Fit one teacher-only axis to teacher rewards; students never fit its slope.
    _,s,v=np.linalg.svd(t-t.mean(0),full_matrices=False)
    axis=v[0];teacher_z=(t-t.mean(0))@axis;teacher_r=r[ids['teacher']]
    beta=float(teacher_z@(teacher_r-teacher_r.mean())/(teacher_z@teacher_z))
    predicted=beta*(delta@axis)
    actual=r[ids['current']]-r[ids['original']]
    assert np.max(np.abs(actual-np.array([a['adapted_pickscore']-a['original_pickscore'] for a in row['samples']])))<1e-5
    teacher_residual=teacher_r-teacher_r.mean()-beta*teacher_z
    sample_cos=np.sum(delta*(t.mean(0)-o),axis=1)/np.maximum(np.linalg.norm(delta,axis=1)*np.linalg.norm(t.mean(0)-o,axis=1),1e-30)
    return dict(prompt_id=row['prompt_id'],distance_reconstruction_error=error,
        teacher_axis_variance_fraction=float(s[0]**2/(s@s)),
        teacher_reward_axis_r2=float(1-(teacher_residual@teacher_residual)/np.sum((teacher_r-teacher_r.mean())**2)),
        centroid_progress_fraction=float(mean_delta@direction/(direction@direction)),
        centroid_direction_cosine=float(mean_delta@direction/max(np.linalg.norm(mean_delta)*np.linalg.norm(direction),1e-30)),
        sample_descent_cosine_mean=float(sample_cos.mean()),
        teacher_axis_predicted_gain=predicted.tolist(),actual_gain=actual.tolist(),
        teacher_axis_prediction_rmse=float(np.sqrt(np.mean((predicted-actual)**2))),
        mean_shift_fraction_of_metric_displacement=float(np.sum(mean_delta**2)/np.mean(np.sum(delta**2,axis=1))),
        reward_gain=float(actual.mean()),transport_improvement=row['transport_improvement'])

def best_of(scores,k):
    return np.mean([scores[:,subset].max(axis=1) for subset in itertools.combinations(range(scores.shape[1]),k)],axis=0)

def analyze(rows):
    original=np.array([[s['original_pickscore'] for s in r['samples']] for r in rows])
    current=np.array([[s['adapted_pickscore'] for s in r['samples']] for r in rows])
    gain=current-original;pg=gain.mean(1)
    records=[geometric(r) for r in rows]
    within=float(gain.var(axis=1,ddof=1).mean())
    between_raw=float(pg.var(ddof=1)-within/4)
    between=max(0,between_raw)
    # Existing seeds are exploratory, not a second independent evaluation.
    half_a=gain[:,:2].mean(1);half_b=gain[:,2:].mean(1)
    report=dict(gain=ci(pg),sample_gain=summary(gain.ravel()),
        mean_absolute_sample_change=float(np.abs(gain).mean()),
        absolute_change_to_signed_gain_ratio=float(np.abs(gain).mean()/abs(gain.mean())),
        sample_win_fraction=ci((gain>0).mean(1)),prompt_win_fraction=ci(pg>0),
        sample_gain_above_01_fraction=ci((gain>.1).mean(1)),sample_loss_below_minus01_fraction=ci((gain<-.1).mean(1)),
        trimmed_prompt_means={str(trim):float(np.sort(pg)[trim:len(pg)-trim].mean()) for trim in [0,10,20,40]},
        leave_best_10_prompts_out=float(np.sort(pg)[:-10].mean()),leave_worst_10_prompts_out=float(np.sort(pg)[10:].mean()),
        teacher_gap_closed=float(pg.mean()/np.mean([r['teacher_pickscore']-r['original_pickscore'] for r in rows])),
        original_teacher_gap=float(np.mean([r['teacher_pickscore']-r['original_pickscore'] for r in rows])),
        seed_split_gain_correlation=float(np.corrcoef(half_a,half_b)[0,1]),
        seed_split_gain_sign_agreement=float(np.mean((half_a>0)==(half_b>0))),
        seed_split_mean_gains=[float(half_a.mean()),float(half_b.mean())],
        noise=dict(within_prompt_variance=within,between_prompt_variance_raw=between_raw,
            between_prompt_variance_nonnegative=between,
            estimated_se_by_prompts_and_seeds={str(n):{str(m):math.sqrt((between+within/m)/n) for m in [1,4,8,16]} for n in [32,64,200,500]},
            prompts_for_80pct_power_at_observed_effect_by_seeds={str(m):math.ceil((1.96+.841621)**2*(between+within/m)/pg.mean()**2) for m in [1,4,8,16]},
            caveat='Exploratory random-effects estimate from four paired seeds; ignores training-seed variation. Power uses the noisy observed effect and normal approximation.'),
        geometry={k:ci([r[k] for r in records]) for k in ['teacher_axis_variance_fraction','teacher_reward_axis_r2','centroid_progress_fraction','centroid_direction_cosine','sample_descent_cosine_mean','teacher_axis_prediction_rmse','mean_shift_fraction_of_metric_displacement']},
        reward_gain_transport_improvement_spearman=float(spearmanr(pg,[r['transport_improvement'] for r in rows]).statistic),
        image_change=dict(mean_pixel_mse=float(np.mean([s['pixel_mse'] for r in rows for s in r['samples']])),
            median_pixel_rmse=float(np.median([math.sqrt(s['pixel_mse']) for r in rows for s in r['samples']])),
            feature_drift_in_subspace=ci([r['projected_drift_squared'] for r in rows]),
            feature_drift_outside_subspace=ci([r['preservation_squared'] for r in rows])),
        diversity_change=ci([r['adapted_diversity_squared']-r['original_diversity_squared'] for r in rows]),
        pixel_diversity_change=ci([r['adapted_pixel_diversity']-r['original_pixel_diversity'] for r in rows]),
        reranking={str(k):{'base_vs_random':ci(best_of(original,k)-original.mean(1)),
            'adapted_vs_base_same_k':ci(best_of(current,k)-best_of(original,k))} for k in [1,2,4]},
        geometry_records=records)
    predicted=np.array([r['teacher_axis_predicted_gain'] for r in records])
    report['geometry']['predicted_vs_actual_sample_gain_correlation']=float(np.corrcoef(predicted.ravel(),gain.ravel())[0,1])
    report['geometry']['predicted_vs_actual_sign_agreement']=float(np.mean((predicted>0)==(gain>0)))
    report['geometry']['predicted_mean_gain']=ci(predicted.mean(1))
    return report,gain

def main():
    sources={name:ROOT/path/'evaluation.jsonl.gz' for name,path in [('DPO','evaluation-dpo-250'),('OT','reference-ot-250-a6000')]}
    data={name:read(path) for name,path in sources.items()}
    for a,b in zip(data['DPO'],data['OT']):
        assert a['prompt_id']==b['prompt_id']
        assert [s['seed'] for s in a['samples']]==[s['seed'] for s in b['samples']]
        assert [s['original_pickscore'] for s in a['samples']]==[s['original_pickscore'] for s in b['samples']]
        assert a['original_transport']==b['original_transport']
    assert len(data['DPO'])==len(data['OT'])==200
    result=dict(scope='Matched A6000 final DPO/OT evaluations: 200 reused development prompts x four identical seeds. No trained weights used.',
        sources={name:dict(path=str(p.relative_to(HERE.parent)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for name,p in sources.items()},
        inference='Confidence intervals resample prompts, retaining their four seeds together; exploratory, no multiple-testing correction or training-seed uncertainty.',
        geometry_caveat='Metric-space coordinates recovered from complete pairwise distances, not original pooled features or generator parameters. Teacher-axis reward calibration fits teachers only. Direction statistics describe endpoints, not optimizer gradients.',
        reranking_caveat='Best-of-k maximizes the same PickScore used for evaluation, so this is an inference-compute/reward-ceiling control, not independent evidence of human quality. Best-of-2 averages all six subsets of four saved seeds.')
    gains={}
    for name,rows in data.items():
        result[name],gains[name]=analyze(rows)
        print(name,json.dumps({k:v for k,v in result[name].items() if k!='geometry_records'}),flush=True)
    d,o=gains['DPO'],gains['OT']
    result['method_comparison']=dict(dpo_minus_ot=ci((d-o).mean(1)),
        sample_gain_correlation=float(np.corrcoef(d.ravel(),o.ravel())[0,1]),
        prompt_gain_correlation=float(np.corrcoef(d.mean(1),o.mean(1))[0,1]),
        both_positive_fraction=ci(((d>0)&(o>0)).mean(1)),both_negative_fraction=ci(((d<0)&(o<0)).mean(1)),
        opposite_sign_fraction=ci(((d>0)!=(o>0)).mean(1)))
    (HERE/'artifact-followup.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('method comparison',json.dumps(result['method_comparison']),flush=True)

if __name__=='__main__':main()
