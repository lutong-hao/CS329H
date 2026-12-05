"""Summarize root-cause GPU controls without treating selected epsilons as benchmarks."""
import argparse
from collections import defaultdict
import datetime
import json
from pathlib import Path
import statistics


def read(path,default):
    return json.loads(path.read_text()) if path.exists() else default


def stats(values):
    if not values:return dict(count=0)
    return dict(count=len(values),mean=statistics.mean(values),minimum=min(values),maximum=max(values),median=statistics.median(values))


def best_error(rows,key):
    if not rows:return None
    best=min(rows,key=lambda r:r[key])
    return dict(epsilon=best['epsilon'],relative_error=best[key],
        analytic=best.get('analytic',best.get('analytic_full_directional_derivative')),
        central_difference=best.get('central_difference'),
        interpretation='Minimum over the explicitly recorded epsilon grid; not an independent validation sample or proof of global correctness.')


def summarize(results):
    root=results/'root-cause';precision=results/'precision-control'
    gradients=read(root/'gradients.json',[]);updates=read(root/'updates.json',[])
    stages=read(root/'stages.json',[]);modes=read(root/'forward-modes.json',[])
    norms={(r['guidance'],r['seed'],r['horizon']):r['gradient_norm'] for r in gradients}
    stage_groups=defaultdict(list)
    for r in stages:stage_groups[r['stage'],r.get('step'),r['direction']].append(r)
    stage_summary=[]
    for (stage,step,direction),rows in stage_groups.items():
        ordered=sorted(rows,key=lambda r:r['epsilon'])
        stage_summary.append(dict(stage=stage,step=step,direction=direction,
            best=best_error(ordered,'relative_error'),epsilon_sweep=ordered))
    trial_groups=defaultdict(list)
    for r in updates:trial_groups[r['guidance'],r['seed'],r['direction_horizon']].append(r)
    per_case=[]
    for (guidance,seed,horizon),rows in sorted(trial_groups.items()):
        rows=sorted(rows,key=lambda r:r['epsilon']);full_norm=norms.get((guidance,seed,10))
        raw_cosine=rows[0]['analytic_full_directional_derivative']/full_norm if full_norm else None
        cosine=max(-1.,min(1.,raw_cosine)) if raw_cosine is not None else None
        per_case.append(dict(guidance=guidance,seed=seed,direction_horizon=horizon,
            direction_gradient_norm=norms.get((guidance,seed,horizon)),full_gradient_norm=full_norm,
            cosine_to_full_computed_gradient=cosine,cosine_unclamped_roundoff_check=raw_cosine,
            positive_gain_count=sum(r['reward_gain']>0 for r in rows),tested_epsilons=len(rows),
            best_fd=best_error(rows,'fd_relative_error'),epsilon_sweep=rows))
    grouped_trials=defaultdict(list)
    for r in updates:grouped_trials[r['guidance'],r['direction_horizon'],r['epsilon']].append(r)
    update_summary=[]
    for (guidance,horizon,epsilon),rows in sorted(grouped_trials.items()):
        update_summary.append(dict(guidance=guidance,direction_horizon=horizon,epsilon=epsilon,
            samples=len(rows),seeds=[r['seed'] for r in rows],positive_gain_count=sum(r['reward_gain']>0 for r in rows),
            positive_gain_fraction=statistics.mean(r['reward_gain']>0 for r in rows),
            actual_gain=stats([r['reward_gain'] for r in rows]),predicted_gain=stats([r['predicted_gain'] for r in rows]),
            actual_to_predicted_ratio=stats([r['reward_gain']/r['predicted_gain'] for r in rows if abs(r['predicted_gain'])>1e-12]),
            fd_relative_error=stats([r['fd_relative_error'] for r in rows])))
    precision_rows=read(precision/'records.json',[]);precision_summary=[]
    for row in precision_rows:
        r={k:v for k,v in row.items() if k!='records'}
        r['best_fd']=best_error(row.get('records',[]),'relative_error')
        if r['best_fd'] is not None:r['best_fd']['analytic']=row['analytic_derivative']
        r['epsilon_sweep']=row.get('records',[]);precision_summary.append(r)
    return dict(generated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope='Fresh zero-output SD1.5 LoRA, controlled local derivatives and single-sample parameter moves. No trained-checkpoint audit or population-quality inference.',
        source_results=str(results.resolve()),
        completion={'root_cause':read(root/'complete.json',None),'precision':read(precision/'complete.json',None),'precision_error':read(precision/'error.json',None)},
        sample_counts={'stage_checks':len(stages),'gradient_cases':len(gradients),'update_trials':len(updates),'forward_mode_checks':len(modes),'precision_cases':len(precision_rows)},
        forward_modes={'maximum_score_span':max((r['score_span'] for r in modes),default=None),'exact_score_agreement_all_tested':all(r['score_span']==0 for r in modes) if modes else None,'tested_states':modes,'limit':'Agreement only covers recorded configurations and parameter perturbations.'},
        stage_accuracy=stage_summary,local_update_cases=per_case,local_update_summary=update_summary,
        precision_accuracy=precision_summary,precision_forward_response=read(precision/'precision-response-comparison.json',[]),
        interpretation_limits=[
            'Best finite-difference errors are selected over epsilon; every selected error is accompanied by epsilon and the complete tested grid.',
            'Small epsilon can amplify floating-point forward errors; large epsilon can expose curvature. Exact baseline repeats do not bound perturbed-forward rounding.',
            'Independent stage agreement and identical tested forward modes reduce evidence for a simple broken backward or mode mismatch; they do not prove the full-chain derivative valid.',
            'Cosines compare computed derivatives. A suffix derivative holds its prefix fixed; it is not generally the full-generation derivative.',
            'Reward gains are in-sample local moves on chosen seeds; success counts across epsilon grids are descriptive and not independent statistical samples.',
            'FP64 results, when present, isolate UNet and latent arithmetic with a latent-only objective. They do not by themselves validate VAE/PickScore derivatives or training usefulness.',
            'Backtracking enforces training improvement by selection; evaluate held-out outcomes and extra forward cost before calling it a training solution.'
        ])


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=here/'collected/results');parser.add_argument('--output',type=Path,default=here/'root-results-summary.json');args=parser.parse_args()
    summary=summarize(args.results);args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    compact={'sample_counts':summary['sample_counts'],'forward_mode_maximum_span':summary['forward_modes']['maximum_score_span'],
        'stage_best':[dict(stage=r['stage'],step=r['step'],direction=r['direction'],best=r['best']) for r in summary['stage_accuracy']],
        'updates':summary['local_update_summary'],
        'precision_best':[dict(precision=r['precision'],case=r['case'],gradient_norm=r.get('gradient_norm'),cosine_to_fp32_gradient=r.get('cosine_to_fp32_gradient'),best=r['best_fd']) for r in summary['precision_accuracy']]}
    print(json.dumps(compact,indent=2,allow_nan=False))

if __name__=='__main__':main()
