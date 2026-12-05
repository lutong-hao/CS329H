"""Recompute matched-preservation seed contrasts and existing fidelity strata."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];a.out.mkdir(parents=True,exist_ok=True)
    source=root/'output/synthetic-paper/data/final-results.json'
    d=json.loads(source.read_text());rows=d['rows'];assert len(rows)==1824
    archived=json.loads((root/'output/synthetic-compact-v2/matched-error-interpolation.json').read_text())
    gate=json.loads((root/'configs/cloud_64d_continue.json').read_text())['generator_gate']
    readiness={}
    for key,r in d['readiness'].items():
        world,seed,_=key.split('/');seed=int(seed.removeprefix('seed'))
        passed=[]
        for kind in ['teacher','student']:
            q=r[kind];lo,hi=gate['content_variance_ratio']
            ok=q['style_tv']<=gate['max_style_tv'] and lo<=q['content_variance_ratio']<=hi and q['style_distance_ratio']<=gate['max_style_distance_ratio']
            assert ok==q['passed'];passed.append(ok)
        final=all(passed) and r['teacher_utility_gap']>0;assert final==r['passed']
        readiness[world,seed]=final
    result=[];baseline=[]
    for record in archived:
        if record['target']!=.1:continue
        values=[];brackets=[]
        for seed in range(4):
            paired=[];bb=[]
            for method in ['preference','projected_isotropic']:
                selected=sorted([r for r in rows if r['world']==record['world'] and r['condition']==record['condition'] and r['seed']==seed and r['spec']['method']==method],key=lambda r:r['test']['normalized_preservation_error'])
                assert len(selected)==19 and all(r['step']==400 and r['spec']['lr']==.0003 for r in selected)
                xx=np.array([r['test']['normalized_preservation_error'] for r in selected]);i=np.searchsorted(xx,.1)
                assert 0<i<len(xx),'No extrapolation permitted'
                lo,hi=selected[i-1:i+1];alpha=(.1-xx[i-1])/(xx[i]-xx[i-1])
                value=(1-alpha)*lo['test']['teacher_gap_closed']+alpha*hi['test']['teacher_gap_closed']
                paired.append(value);bb.append(dict(method=method,lower_error=float(xx[i-1]),upper_error=float(xx[i]),
                    lower_lambda=lo['spec']['lambda'],upper_lambda=hi['spec']['lambda'],interpolation_weight=float(alpha)))
            values.append(paired);brackets.append(bb)
        values=np.array(values);np.testing.assert_allclose(values,record['per_seed'],atol=1e-12)
        differences=100*(values[:,0]-values[:,1]);ok=[readiness[record['world'],seed] for seed in range(4)]
        qualified=differences[np.array(ok)]
        result.append(dict(world=record['world'],condition=record['condition'],target=.1,per_seed_percent=(values*100).tolist(),
            paired_gain_pp=differences.tolist(),mean_gain_pp=float(differences.mean()),sd_gain_pp=float(differences.std(ddof=1)),
            min_gain_pp=float(differences.min()),max_gain_pp=float(differences.max()),positive_seeds=int((differences>0).sum()),
            generator_gate_pass=ok,qualified_count=int(sum(ok)),qualified_mean_gain_pp=float(qualified.mean()) if len(qualified) else None,
            interpolation_brackets=brackets))
    for method in ['preference','projected_isotropic']:
        subset=[r for r in rows if r['world']=='styles3_rank8' and r['condition']=='learned' and r['spec']['method']==method]
        for penalty in sorted(set(r['spec']['lambda'] for r in subset)):
            rr=sorted([r for r in subset if r['spec']['lambda']==penalty],key=lambda r:r['seed'])
            assert [r['seed'] for r in rr]==list(range(4))
            baseline.append(dict(method=method,penalty=penalty,
                error=float(np.mean([r['test']['normalized_preservation_error'] for r in rr])),
                gap_percent=float(np.mean([100*r['test']['teacher_gap_closed'] for r in rr]))))
    report=dict(status='completed',source=str(source.relative_to(root)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        rows_verified=1824,seed_count=4,matched_target=.1,generator_gate=gate,conditions=result,baseline_means=baseline,
        uncertainty='All four paired seed differences and their sample SD/range; no normal approximation, significance claim, or narrow bootstrap interval from n=4.',
        fidelity_rule='Reuse archived validation generator gates without changing thresholds; all seeds remain in main estimates. Qualified summaries are descriptive strata, not a new preregistered experiment.',
        limitations=['No fidelity-qualified baseline seeds exist; this sensitivity analysis cannot validate the baseline gain on passing generators.',
            'Passing 8/16-style worlds test different distributions, not corrected versions of the baseline.',
            'Interpolated test curves are descriptive, not achievable models or independent model-selection estimates.'])
    (a.out/'synthetic_seed_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Recomputed 48 seed-by-condition pairs; all match archived values. Gate:',gate)
    for r in result:print(r['world'],r['condition'],'gain',r['mean_gain_pp'],'range',[r['min_gain_pp'],r['max_gain_pp']],'qualified',r['qualified_count'])


if __name__=='__main__':main()
