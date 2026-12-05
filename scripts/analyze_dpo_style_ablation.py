"""Audit completed DPO endpoints and reproduce the original table's statistic."""
from pathlib import Path
import argparse
import bisect
import csv
import hashlib
import itertools
import json
import math
import statistics


def bracket(rows, target):
    rows = sorted(rows, key=lambda r:r['test']['normalized_preservation_error'])
    errors = [r['test']['normalized_preservation_error'] for r in rows]
    i = bisect.bisect_left(errors, target)
    if i < len(rows) and errors[i] == target:
        return dict(value=rows[i]['test']['teacher_gap_closed'], exact=rows[i]['source'])
    if i == 0 or i == len(rows):
        return dict(value=None, measured_error_range=[errors[0],errors[-1]], reason='Target not bracketed; no extrapolation')
    lo, hi = rows[i-1:i+1]
    weight = (target-errors[i-1])/(errors[i]-errors[i-1])
    return dict(value=(1-weight)*lo['test']['teacher_gap_closed']+weight*hi['test']['teacher_gap_closed'],
        lower_error=errors[i-1],upper_error=errors[i],weight=weight,
        lower_setting=lo['spec'],upper_setting=hi['spec'],
        lower_source=lo['source'],upper_source=hi['source'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args()
    directory=a.directory
    plan=json.loads((directory/'protocol.json').read_text())
    source=directory/'metrics.json';data=json.loads(source.read_text());rows=data['rows']
    assert data['status']=='completed'
    settings=list(itertools.product(plan['learning_rates'],plan['betas']))
    if (directory/'additional-protocol.json').exists():
        extra=json.loads((directory/'additional-protocol.json').read_text())
        settings += [(s['lr'],s['beta']) for s in extra['settings']]
    expected={(f'styles{n}_rank8',s,lr,b,step) for n,s,(lr,b),step in itertools.product(
        plan['styles'],plan['seeds'],settings,plan['steps'])}
    keys=[(r['world'],r['seed'],r['spec']['lr'],r['spec']['beta'],r['step']) for r in rows]
    assert len(rows)==len(expected)==len(set(keys)) and set(keys)==expected
    for r in rows:
        assert r['spec']['method']=='dpo'
        assert all(math.isfinite(v) for v in r['test'].values() if isinstance(v,(int,float)))
    results=[];means=[];sensitivity=[]
    for styles,step in itertools.product(plan['styles'],plan['steps']):
        world=f'styles{styles}_rank8'
        per_seed=[bracket([r for r in rows if r['world']==world and r['seed']==s and r['step']==step],plan['matched_error']) for s in plan['seeds']]
        values=[r['value'] for r in per_seed]
        results.append(dict(world=world,steps=step,target=plan['matched_error'],per_seed=per_seed,
            all_four_seeds_bracketed=all(x is not None for x in values),
            mean_percent=100*statistics.mean(values) if all(x is not None for x in values) else None,
            sample_sd_percent=100*statistics.stdev(values) if all(x is not None for x in values) else None))
        for variant in ['nondominated_envelope']+[f'lr={lr:g}' for lr in sorted({lr for lr,b in settings})]:
            estimates=[]
            for seed in plan['seeds']:
                candidates=[r for r in rows if r['world']==world and r['seed']==seed and r['step']==step]
                if variant=='nondominated_envelope':
                    frontier=[];best=-float('inf')
                    for row in sorted(candidates,key=lambda r:(r['test']['normalized_preservation_error'],-r['test']['teacher_gap_closed'])):
                        if row['test']['teacher_gap_closed']>best:
                            frontier.append(row);best=row['test']['teacher_gap_closed']
                    candidates=frontier
                else:
                    lr=float(variant.split('=')[1]);candidates=[r for r in candidates if r['spec']['lr']==lr]
                estimates.append(bracket(candidates,plan['matched_error']))
            values=[r['value'] for r in estimates]
            sensitivity.append(dict(world=world,steps=step,variant=variant,per_seed=estimates,
                mean_percent=100*statistics.mean(values) if all(v is not None for v in values) else None))
        for lr,beta in settings:
            rr=sorted([r for r in rows if r['world']==world and r['step']==step and r['spec']['lr']==lr and r['spec']['beta']==beta],key=lambda r:r['seed'])
            assert [r['seed'] for r in rr]==plan['seeds']
            means.append(dict(world=world,steps=step,lr=lr,beta=beta,
                preservation_error=statistics.mean(r['test']['normalized_preservation_error'] for r in rr),
                gap_closed_percent=100*statistics.mean(r['test']['teacher_gap_closed'] for r in rr)))
    feasible=[]
    for styles,step in itertools.product(plan['styles'],plan['steps']):
        world=f'styles{styles}_rank8';chosen=[]
        for seed in plan['seeds']:
            candidates=[r for r in rows if r['world']==world and r['seed']==seed and r['step']==step and r['test']['normalized_preservation_error']<=plan['matched_error']]
            best=max(candidates,key=lambda r:r['test']['teacher_gap_closed'])
            chosen.append({'seed':seed,'source':best['source'],'spec':best['spec'],
                'gap_closed_percent':100*best['test']['teacher_gap_closed'],
                'preservation_error':best['test']['normalized_preservation_error']})
        feasible.append(dict(world=world,steps=step,mean_percent=statistics.mean(r['gap_closed_percent'] for r in chosen),
            mean_error=statistics.mean(r['preservation_error'] for r in chosen),per_seed=chosen,
            interpretation='Descriptive per-seed maximum among measured settings under the error cap; not validation-selected and not an interpolation at the target.'))
    report=dict(status='completed',best_measured_under_cap=feasible,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        unique_trajectories=len(expected)//len(plan['steps']),endpoints_verified=len(rows),
        matched_preservation=results,mean_points=means,interpolation_sensitivity=sensitivity,
        settings_per_world=len(settings),
        reward_corruption='Use the same styles3_rank8 result at each corruption level: the original ablation changes the OT reward only, not DPO labels or its reference. This is not a label-corruption experiment.',
        limitations=['Four seeds, descriptive interpolation of measured test curves, not independent policy selection.',
            'Different beta/learning-rate settings may supply the two interpolation endpoints; no interpolated model was trained.',
            '400 versus 8000 updates distinguish equal-update and extended-DPO budgets; neither is guaranteed equal compute.',
            'Original generator-readiness failures are retained; no seed is removed.'])
    # Check whether the displayed conclusion depends on using adjacent points
    # rather than each method's measured nondominated envelope.
    ot_path=directory/'original-ot-results.json'
    if ot_path.exists():
        ot=json.loads(ot_path.read_text());comparisons=[]
        for styles,method in itertools.product(plan['styles'],['preference','projected_isotropic']):
            world=f'styles{styles}_rank8';estimates=[]
            for seed in plan['seeds']:
                candidates=[dict(r,source=f"original/{world}/seed{seed}/{r['spec']['method']}/lambda{r['spec']['lambda']}") for r in ot['rows'] if r['world']==world and r['condition']=='learned' and r['spec']['method']==method and r['seed']==seed]
                frontier=[];best=-float('inf')
                for row in sorted(candidates,key=lambda r:(r['test']['normalized_preservation_error'],-r['test']['teacher_gap_closed'])):
                    if row['test']['teacher_gap_closed']>best:
                        frontier.append(row);best=row['test']['teacher_gap_closed']
                estimates.append(bracket(frontier,plan['matched_error']))
            values=[e['value'] for e in estimates]
            comparisons.append(dict(world=world,method=method,steps=400,variant='nondominated_envelope',
                per_seed=estimates,mean_percent=100*statistics.mean(values) if all(v is not None for v in values) else None))
        report['ot_envelope_sensitivity']=comparisons
    (directory/'matched-preservation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (directory/'matched-preservation.csv').open('w',newline='') as stream:
        fields=['world','steps','target','mean_percent','sample_sd_percent','all_four_seeds_bracketed']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in results:writer.writerow({k:row[k] for k in fields})
    with (directory/'setting-means.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(means[0]));writer.writeheader();writer.writerows(means)
    print(json.dumps({k:report[k] for k in ['status','unique_trajectories','endpoints_verified']},indent=2))
    for row in results:print(row['world'],row['steps'],row['mean_percent'])


if __name__=='__main__':main()
