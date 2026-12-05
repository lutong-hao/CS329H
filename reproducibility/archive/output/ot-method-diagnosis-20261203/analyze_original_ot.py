"""CPU-only audit of the original 1000-prompt OT250 artifact bundle.

Reads saved logs/evaluations and reconstructs metric coordinates, never model
weights, optimizer gradients, or fresh images. Does not modify source artifacts.
"""
from pathlib import Path
import collections
import gzip
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import torch
from geomloss import SamplesLoss

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
ROOT=WORK/'output/gpu-diagnostics-20261203/code/results'
OLD=WORK/'output/training-investigation-20261203'
OT=ROOT/'public1k-debug-2026-12-03/public1k64-pres1e-2-256-min14-dev200-fp32'
EVAL=ROOT/'dpo-final-2026-12-03/reference-ot-250-a6000'
SOURCES={}

def read(path):
    SOURCES[str(path.relative_to(WORK))]=hashlib.sha256(path.read_bytes()).hexdigest()
    if path.name.endswith('.jsonl.gz'):
        return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
    if path.suffix=='.jsonl':return [json.loads(x) for x in path.read_text().splitlines()]
    return json.loads(path.read_text())

def stats(values):
    a=np.asarray(list(values),float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
                p05=float(np.quantile(a,.05)),p25=float(np.quantile(a,.25)),p75=float(np.quantile(a,.75)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)))

def pearson(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None

def bootstrap(values):
    a=np.asarray(values,float);rng=np.random.default_rng(329)
    means=a[rng.integers(len(a),size=(4000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),unit='whole prompt; fixed adapter and four saved seeds')

def main():
    torch.set_num_threads(2)
    train=read(OT/'train.jsonl');cfg=read(OT/'resolved-config.json');geom=read(OT/'geometry-report.json')
    ev=read(EVAL/'evaluation.jsonl.gz');contract=read(EVAL/'evaluation-contract.json')
    report=read(EVAL/'evaluation-report.json')
    dpo=read(ROOT/'dpo-final-2026-12-03/evaluation-dpo-250/evaluation.jsonl.gz')
    dpotrain=read(ROOT/'dpo-final-2026-12-03/training/train.jsonl')
    follow=read(OLD/'artifact-followup.json');mechanisms=read(OLD/'mechanisms.json')
    assert len(train)==250 and len(ev)==200
    assert [r['prompt_id'] for r in ev]==[r['prompt_id'] for r in dpo]
    assert all(a['seed']==b['seed'] and a['original_pickscore']==b['original_pickscore'] for x,y in zip(ev,dpo) for a,b in zip(x['samples'],y['samples']))
    ids=[pid for r in train for pid in r['prompt_ids']]
    counts=[x['student'] for r in train for x in r['ot_sample_counts']]
    windows={}
    for start,end in [(1,50),(51,100),(101,150),(151,200),(201,250)]:
        rs=[r for r in train if start<=r['step']<=end]
        windows[f'{start}-{end}']={k:float(np.mean([r[k] for r in rs])) for k in ['loss','transport','preservation','pickscore_gain','grad_norm','student_pickscore','teacher_pickscore','projected_drift_squared']}
        windows[f'{start}-{end}']['weighted_preservation']=.01*windows[f'{start}-{end}']['preservation']
    training=dict(updates=len(train),prompt_draws=len(ids),unique_prompts=len(set(ids)),visits_histogram=dict(collections.Counter(collections.Counter(ids).values())),
        accumulated_prompts_per_update=dict(collections.Counter(len(r['prompt_ids']) for r in train)),
        student_and_teacher_count_per_prompt=stats(counts),total_student_training_draws=sum(counts),
        every_student_count_equals_teacher=all(x['student']==x['teacher'] for r in train for x in r['ot_sample_counts']),
        raw_gradient_norm=stats(r['grad_norm'] for r in train),clip_threshold=cfg['max_grad_norm'],
        fraction_clipped=float(np.mean([r['grad_norm']>cfg['max_grad_norm'] for r in train])),
        clipping_multiplier=stats(min(1.,cfg['max_grad_norm']/(r['grad_norm']+1e-6)) for r in train),
        first_step=dict(step=train[0]['step'],preservation=train[0]['preservation'],raw_gradient_norm=train[0]['grad_norm']),
        loss=stats(r['loss'] for r in train),transport=stats(r['transport'] for r in train),
        weighted_preservation=stats(.01*r['preservation'] for r in train),
        weighted_preservation_to_transport_ratio=stats(.01*r['preservation']/r['transport'] for r in train),
        fraction_steps_weighted_preservation_exceeds_transport=float(np.mean([.01*r['preservation']>r['transport'] for r in train])),
        loss_bookkeeping_max_error=max(abs(r['loss']-(r['transport']+.01*r['preservation'])) for r in train),
        logged_hours=sum(r['step_seconds'] for r in train)/3600,windows=windows,
        caveats=['Rows are pre-update observations on four different prompts each step; loss-window trends are not repeated evaluation of a fixed training batch.',
                 'Raw combined gradient norms are saved, but separate transport/preservation parameter gradients and actual Adam displacements are not.',
                 'All-step clipping does not itself prove a tiny Adam step; constant gradient rescaling largely cancels in Adam moment normalization.'])
    eigen=np.array(geom['eigenvalues']);prob=eigen/eigen.sum()
    local={}
    for split in ['train','heldout']:
        rs=[r for r in geom['conditional_geometry']['per_prompt'] if r['split']==split]
        local[split]=dict(prompts=len(rs),numerical_rank_histogram=dict(collections.Counter(r['rank'] for r in rs)),
            effective_rank=stats(r['effective_rank'] for r in rs),top_eigenvalue_fraction=stats(r['top_eigenvalue_fraction'] for r in rs),
            fraction_top_eigenvalue_above_99pct=float(np.mean([r['top_eigenvalue_fraction']>.99 for r in rs])),
            largest_eigenvalue=stats(r['eigenvalues'][0] for r in rs),second_eigenvalue=stats(r['eigenvalues'][1] for r in rs),
            top_over_second_ratio=stats(r['eigenvalues'][0]/r['eigenvalues'][1] for r in rs))
    geometry=dict(feature_dimension=geom['feature_dimension'],global_selected_rank=geom['rank'],training_gradients=geom['train_gradients'],global_numerical_rank=geom['numerical_rank'],
        global_effective_rank=float(np.exp(-np.sum(prob[prob>0]*np.log(prob[prob>0])))),global_top_eigenvalue_fraction=float(prob[0]),
        train_retained_energy=geom['retained_energy'],heldout_retained_energy=geom['heldout_retained_energy'],rank_comparison=geom['rank_comparison'],
        anchors_per_prompt=geom['anchors_per_prompt'],local_geometry=local,source_reward_separation=geom['source_reward_separation'],
        teacher_count_histogram=geom['teacher_count_histogram'],original_anchor_count_histogram=geom['original_anchor_count_histogram'],
        target_weighting=geom['teacher'],gradient=geom['gradient'],anchor_weighting=geom['anchor_weighting'],
        caveat='Numerical rank and retained gradient energy are not useful-information dimensions or reward accuracy. Nearly rank-one H_c is an observed spectrum, not proof of estimation failure.')
    objective_increase=[.01*r['preservation_squared']-r['transport_improvement'] for r in ev]
    gains=np.array([[s['adapted_pickscore']-s['original_pickscore'] for s in r['samples']] for r in ev])
    net=float(gains.mean());gap=float(np.mean([r['teacher_pickscore']-r['original_pickscore'] for r in ev]))
    evaluation=dict(prompts=len(ev),samples_per_prompt=4,scalars={k:stats(r[k] for r in ev) for k in ['original_pickscore','adapted_pickscore','teacher_pickscore','original_transport','adapted_transport','transport_improvement','preservation_squared','projected_drift_squared']},
        gain_prompt_bootstrap=bootstrap(gains.mean(1)),net_gain=net,mean_absolute_sample_change=float(np.abs(gains).mean()),
        sample_win_fraction=float((gains>0).mean()),prompt_win_fraction=float((gains.mean(1)>0).mean()),
        teacher_minus_original=gap,fraction_teacher_reward_gap_closed=net/gap,
        combined_objective_original_mean=float(np.mean([r['original_transport'] for r in ev])),
        combined_objective_adapted_mean=float(np.mean([r['adapted_transport']+.01*r['preservation_squared'] for r in ev])),
        combined_objective_increase=stats(objective_increase),prompts_with_combined_objective_increase=sum(v>0 for v in objective_increase),
        weighted_preservation_over_net_transport_improvement=.01*np.mean([r['preservation_squared'] for r in ev])/np.mean([r['transport_improvement'] for r in ev]),
        complement_fraction_of_total_feature_drift=np.mean([r['preservation_squared'] for r in ev])/np.mean([r['preservation_squared']+r['projected_drift_squared'] for r in ev]),
        complement_fraction_of_feature_dimensions=(1280-64)/1280,
        reward_gain_vs_transport_improvement_pearson=pearson([r['pickscore_gain'] for r in ev],[r['transport_improvement'] for r in ev]),
        local_metric_vs_squared_reward_per_prompt_pearson=stats(r['local_metric_reward_check']['pearson_quadratic_vs_squared_reward'] for r in ev),
        caveats=['The combined objective evaluation uses four student samples per held-out prompt, versus 17–32 per training prompt, and different frozen prompt-local anchors.',
                 'The complement contains 1216 of 1280 feature dimensions (95%); 84.96% of drift outside U alone does not prove random or useless motion. The penalty being 81.35 times net OT improvement and all 200 combined objectives worsening are stronger objective-specific evidence.',
                 'Pairwise finite reward-magnitude calibration cannot identify reward sign or parameter-gradient alignment. Pairs share images.',
                 'Evaluation endpoint motion is not an optimizer trajectory or first-step direction; gradients through the generator cannot be recovered from these logs.'])
    # Re-run metric-space OT decomposition on the final matched-A6000 OT250 rows.
    spec=importlib.util.spec_from_file_location('prior_ot_reconstruction',OLD/'investigate.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    solver=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=.8,debias=True,backend='tensorized')
    recon=[]
    for i,row in enumerate(ev):
        q,ids_,_,quality=module.recover(row);t=q[ids_['teacher']];x=q[ids_['original']];y=q[ids_['current']]
        leaf=x.clone().requires_grad_(True);v=solver(leaf,t);gradient=torch.autograd.grad(v,leaf)[0]
        after=solver(y,t);mg=(x.mean(0)-t.mean(0))[None].expand_as(x)/len(x);delta=y-x
        recon.append(dict(prompt_id=row['prompt_id'],original_ot=float(v.detach()),adapted_ot=float(after),
            original_mean_term=float(.5*(x.mean(0)-t.mean(0)).square().sum()),adapted_mean_term=float(.5*(y.mean(0)-t.mean(0)).square().sum()),
            transport_gradient_vs_mean_gradient_cosine=float(torch.nn.functional.cosine_similarity(gradient.flatten(),mg.flatten(),dim=0)),
            observed_endpoint_vs_transport_descent_cosine=float(-(gradient*delta).sum()/(gradient.norm()*delta.norm())),
            directional_slope_along_observed_endpoint=float((gradient*delta).sum()),
            reconstruction_max_error=quality['max_distance_error'],original_ot_error=float(v.detach())-row['original_transport'],adapted_ot_error=float(after)-row['adapted_transport']))
        if (i+1)%50==0:print('Matched OT250 metric reconstruction',i+1,flush=True)
    metric=dict(scope='Exact saved metric distances reconstructed up to isometry; feature-space gradients, not LoRA gradients.',prompts=len(recon),epsilon=.05,
        original_mean_matching_fraction=sum(r['original_mean_term'] for r in recon)/sum(r['original_ot'] for r in recon),
        adapted_mean_matching_fraction=sum(r['adapted_mean_term'] for r in recon)/sum(r['adapted_ot'] for r in recon),
        mean_matching_fraction_of_transport_gain=sum(r['original_mean_term']-r['adapted_mean_term'] for r in recon)/sum(r['original_ot']-r['adapted_ot'] for r in recon),
        transport_gradient_vs_mean_gradient_cosine=stats(r['transport_gradient_vs_mean_gradient_cosine'] for r in recon),
        observed_endpoint_vs_transport_descent_cosine=stats(r['observed_endpoint_vs_transport_descent_cosine'] for r in recon),
        fraction_endpoints_initially_descending=float(np.mean([r['directional_slope_along_observed_endpoint']<0 for r in recon])),
        distance_reconstruction_max_error=max(r['reconstruction_max_error'] for r in recon),
        transport_reproduction_max_error=max(abs(r[k]) for r in recon for k in ['original_ot_error','adapted_ot_error']),per_prompt=recon)
    sft=read(ROOT/'training-artifacts/sft-pickscore-evaluation/report.json')
    synthetic=read(OLD/'synthetic-dpo-comparison.json')
    synthetic_selection=read(WORK/'output/synthetic-final/validation-selected.json')
    synthetic_audit=read(WORK/'output/synthetic-final/audit.json')
    synthetic_config=read(WORK/'configs/cloud_64d_continue.json')['base_config']
    synthetic_plan=read(WORK/'configs/style_reward_rank64.json')
    synthetic_ot=[]
    for setting in synthetic_selection:
        if setting['condition']!='learned' or setting['method']!='preference' or setting['cap']!=.1:continue
        runs=setting['selected']
        synthetic_ot.append(dict(world=setting['world'],selection='Maximize learned validation utility under validation preservation cap 0.1; test metrics not used for selection. This cap uses the validation preservation_error field, not the test normalized_preservation_error scale.',
            seeds=[r['seed'] for r in runs],updates=[r['step'] for r in runs],selected_lambdas=[r['spec']['lambda'] for r in runs],
            teacher_gap_closed=stats(r['test']['teacher_gap_closed'] for r in runs),
            normalized_preservation_error=stats(r['test']['normalized_preservation_error'] for r in runs)))
    for source in ['README.md','synthetic/models.py','synthetic/style_reward_rank.py','synthetic/run.py']:
        path=WORK/source;SOURCES[source]=hashlib.sha256(path.read_bytes()).hexdigest()
    comparisons=dict(dpo=dict(gain=float(np.mean([r['pickscore_gain'] for r in dpo])),same_original_scores_all800=True,
        dpo_minus_ot=bootstrap([a['pickscore_gain']-b['pickscore_gain'] for a,b in zip(dpo,ev)]),logged_hours=sum(r['step_seconds'] for r in dpotrain)/3600,
        caveat='Similar means do not imply the same failure: DPO does not differentiate the full sampler and its sample gains correlate only 0.362 with OT.'),
        sft=dict(prompts=sft['prompts'],images=sft['image_pairs'],gain=sft['metrics']['gain'],limits=sft['limitations'],
        comparison_status='Not matched: 512 pixels/30 DDIM steps, 50 different development prompts, PIL preprocessing, other training exposures.'),
        synthetic_ot=dict(audit=synthetic_audit,all_seven_learned_worlds_validation_cap_01=synthetic_ot,
            vector_dimension=synthetic_config['dim'],training_contexts=synthetic_config['train_contexts'],prompts_per_update=synthetic_config['prompts_per_step'],
            samples_per_prompt=synthetic_config['samples_per_prompt'],updates=synthetic_plan['adapt_steps'],
            prompt_draws_per_run=synthetic_config['prompts_per_step']*synthetic_plan['adapt_steps'],
            learning_rate=synthetic_plan['adapt_lr'],sample_steps=synthetic_config['sample_steps'],teacher_bank_per_context=synthetic_config['teacher_bank'],
            anchors_per_context=synthetic_config['anchors'],lambdas_per_world=len(synthetic_plan['lambdas']),
            relevant_differences=['Synthetic outputs are direct 64D vectors with an identity feature encoder; no image decoder or PickScore image-encoder Jacobian.',
                'Synthetic denoiser uses stable velocity prediction and adapts every denoiser parameter, versus rank-8 LoRA in an image UNet.',
                'Synthetic content/style factors and clean utility are controlled; the true utility is bilinear, with per-context rank-one geometry by design.',
                'Retained rank k equals the known experimental true rank; learned geometry is audited against truth. Real PickScore has no verified ground-truth subspace.',
                'Synthetic learned-reward fits cover broad vector neighborhoods and 200000 pair comparisons; real PickScore geometry is fixed at cached teacher/original anchors.',
                'The synthetic campaign tests 19 preservation weights per condition and four seeds; the original OT run uses one preservation weight and one training seed.',
                '400 synthetic OT updates at two prompts per update give 800 prompt draws, versus 1000 real OT prompt draws. More synthetic steps alone cannot explain the performance gap.'],
            caveat='Synthetic normalized utility-gap closure is not measured in PickScore units; these are structural comparisons, not a calibrated expected image-training gain.'),
        synthetic_dpo=dict(source=str(OLD/'synthetic-dpo-comparison.json'),scope=synthetic['scope'],synthetic_pair_exposure_ratio=synthetic['synthetic_to_real_dpo_pair_exposure_ratio'],
        caveat='Exposure ratio is about synthetic DPO, not evidence that adding 32x OT steps solves real OT.'))
    findings=[
      dict(finding='The original OT adapter barely moves rewards toward the teacher and fails its held-out combined objective.',evidence='All 200 held-out combined objectives worsen; mean OT improvement is outweighed by lambda*complement drift. Reward gap closure is below 0.4%.',causal_limit='Does not identify which parameter-gradient term or optimizer mechanism caused the drift; evaluation batch size differs. Complement drift fraction alone is not evidence of random or useless motion: the complement occupies 95% of feature dimensions.'),
      dict(finding='Small net reward change is mainly cancellation, not an inactive saved adapter.',evidence='Mean absolute image-score change is about 0.122 versus net 0.01254; sample wins about 51.4%.',causal_limit='Does not audit current loading of unavailable weights.'),
      dict(finding='Actual local geometry and Sinkhorn objective largely reduce to mean matching.',evidence='Hc effective rank around 1.04; >99% mean OT value and feature-gradient cosine near 0.998 to mean matching.',causal_limit='A mean-matching objective may still be useful; this diagnoses restricted distributional sensitivity, not proof of useless reward directions.'),
      dict(finding='Increasing anchors/global rank alone is not the leading supported solution.',evidence='64 anchors/prompt already used; rank 128 adds only 5.39 percentage points of held-out gradient energy.',causal_limit='No rerun compares resulting LoRA outcomes, and current fixed metric could still miss moving directions.'),
      dict(finding='Optimization adequacy is unestablished.',evidence='One visit per prompt, all 250 combined gradients clipped; separate term gradients/actual Adam steps absent.',causal_limit='Clipping does not imply Adam updates too small, and scalar objective weights do not measure gradient opposition.'),
    ]
    out=dict(scope='Original public1k64 OT250 trained checkpoint and matched A6000 saved evaluation, not the fresh four-prompt DPO controls.',
        config=cfg,training=training,geometry=geometry,evaluation=evaluation,metric_reconstruction=metric,
        prior_endpoint_reward_alignment=follow['OT']['geometry'],prior_method_comparison=follow['method_comparison'],
        prior_entropy_sweep={k:v for k,v in mechanisms['entropy_and_counts'].items() if k!='records'},
        comparisons=comparisons,findings=findings,
        unresolved=['Actual transport versus preservation parameter-gradient norms, cosines, and post-Adam displacement alignment for OT250.',
                    'Whether a fixed prompt/noise batch can reduce full OT objective under deterministic updates, including nonlinear reward.',
                    'Whether on-policy refreshed geometry or explicit reward-aligned targets improve independent held-out rewards.',
                    'Whether lower entropy, mean-only OT, full metric OT, or direct reward performs better under equal generator-update budgets.'],
        sources_sha256=SOURCES)
    (HERE/'original-ot-artifact-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k in ['training','evaluation','findings']},indent=2),flush=True)

if __name__=='__main__':main()
