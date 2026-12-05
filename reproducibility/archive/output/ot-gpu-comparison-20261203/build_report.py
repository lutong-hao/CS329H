"""CPU-only report for the actual OT GPU comparison; tolerates partial collection.

Run using /private/tmp/pickscore-review-dec03/bin/python. Reads original outputs
without altering them. All score means weight prompts equally, not images.
"""
from __future__ import annotations
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/ot-comparison-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LAMBDAS = [.01, .001, 0.]
COLORS = ['#2869ad', '#c27118', '#34885b']
CAVEATS = [
    'This is an actual full-count OT/preservation optimization pilot on four original training prompts; it is not a reproduction of the original 1000-prompt checkpoint.',
    'H, U, and H_c are freshly fitted from these four prompts only. Each has 64 source-balanced anchors, including every selected original teacher image. The unavailable original 1000-prompt U is not reused.',
    'Held-out noise means new seeds for these same four training prompts. It is not held-out-prompt evaluation, and does not establish population preference improvement.',
    'The 100 training images use ragged counts 24, 32, 17, and 27. Reported scores average within each prompt, then equally across the four prompts. Sixteen held-out-noise images use four seeds per prompt.',
    'The three preservation weights share initialization, the complete first update, and Adam state. The second-step transport and preservation gradients are reused algebraically at the same parameter state; they are not three independent training replicates.',
    'Training seeds remain fixed to diagnose optimization. Short-horizon fit on these seeds is not evidence of generalization, and a winning preservation weight here is not a validated hyperparameter.',
    'Full ten-step FP32 pathwise gradients retain known numerical conditioning limitations. Deterministic feature replay checks reproducibility, not derivative accuracy.',
    'No prompt or teacher image was selected by image score. The four harmless training prompts were chosen by text review for domain diversity and different original teacher counts; this is a purposive subset.',
    'Raw gradient clipping does not by itself establish small Adam parameter updates. Scalar loss magnitudes do not establish transport/preservation gradient opposition; the component vectors are measured separately here.',
]


def read(path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def fmt(value, digits=5):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f'{value:.{digits}g}'
    return str(value)


def esc(value):
    return html.escape(str(value))


def table(headers, rows):
    if not rows:
        return '<p class="muted">No corresponding result has been collected yet.</p>'
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{esc(fmt(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def embedded_image(path, description):
    return '<img alt="'+esc(description)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def label_parts(label):
    if label == 'common-step1':
        return None, 1
    match = re.fullmatch(r'lambda([0-9.e+-]+)-step([0-9]+)', label)
    return (float(match.group(1)), int(match.group(2))) if match else (None, 0)


def metric_summary(value, lam):
    t, p = value['transport'], value['preservation']
    return dict(transport=t, preservation=p, weighted_preservation=lam*p, total=t+lam*p)


def score_summary(value, baseline, warnings):
    rows = value.get('records', [])
    groups = defaultdict(list)
    samples = {}
    for row in rows:
        key = (str(row['prompt_id']), row['seed'])
        if key in samples:
            warnings.append(f'Duplicate prompt/seed in {value.get("label")}: {key}')
        samples[key] = row['score']
        groups[str(row['prompt_id'])].append(row['score'])
    means = {pid: mean(scores) for pid, scores in groups.items()}
    result = dict(label=value.get('label'), images=len(rows), prompts=len(groups),
                  equal_prompt_mean=mean(means.values()), per_prompt_mean=means,
                  seconds=value.get('seconds'))
    if baseline:
        source = {(str(r['prompt_id']), r['seed']): r['score'] for r in baseline['records']}
        if samples.keys() != source.keys():
            warnings.append(f'{value.get("label")} differs from baseline prompt/seed coverage; paired gain withheld.')
        else:
            gains = defaultdict(list)
            for key, score in samples.items():
                gains[key[0]].append(score-source[key])
            per_prompt = {pid: mean(values) for pid, values in gains.items()}
            result.update(equal_prompt_gain=mean(per_prompt.values()),
                          per_prompt_gain=per_prompt, sample_win_fraction=mean(x>0 for v in gains.values() for x in v),
                          prompt_win_fraction=mean(v>0 for v in per_prompt.values()),
                          mean_absolute_sample_change=mean(abs(x) for v in gains.values() for x in v))
    recorded = value.get('mean_score_equal_prompts')
    if recorded is not None and result['equal_prompt_mean'] is not None and abs(recorded-result['equal_prompt_mean']) > 1e-6:
        warnings.append(f'{value.get("label")} recorded mean differs from independently computed equal-prompt mean.')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=HERE/'collected/results/ot-comparison')
    args = ap.parse_args()
    source = args.results
    warnings = []
    provenance = read(source/'provenance.json', {})
    complete, partial = read(source/'complete.json'), read(source/'partial.json')
    runtime = read(source/'runtime-plan.json', {})
    geometry = read(source/'geometry-report.json', {})
    local_geometry = read(HERE/'pickscore-local-geometry-check.json', {})
    budget = read(HERE/'budget-ledger.json', {})
    recovery=dict(provenance=read(source/'resume-provenance.json'),complete=read(source/'resume-complete.json'),partial=read(source/'resume-partial.json'),
                  validation_evaluation=read(source/'evaluations/resume-step2-validation.json'))
    visual_review = read(HERE/'baseline-visual-review.json', {})
    sampler_visual_review=read(HERE/'sampler-visual-review.json', {})
    independent = read(HERE/'independent-checks.json', {})
    amplification = independent.get('initial_feature_to_parameter_amplification', {})
    feature_oracle = read(HERE/'pilot-feature-oracle.json', {})
    clipping_control = read(HERE/'adam-clipping-ablation.json', {})
    component_predictions=sorted([r for r in independent.get('updates',[]) if r.get('actual_adam_component_predictions')],key=lambda r:(r['step'],-r['lambda']))
    scale_source, sampler_source = source.parent/'ot-step-scale', source.parent/'ot-sampler-control'
    scale_control = dict(summaries=read(scale_source/'summaries.json', []),complete=read(scale_source/'complete.json'),partial=read(scale_source/'partial.json'))
    scale_control['independent_checks']=read(HERE/'step-scale-independent-checks.json',{})
    scale_control['archived_attempt1']=dict(partial=read(source.parent/'ot-step-scale-attempt1/partial.json'),provenance=read(source.parent/'ot-step-scale-attempt1/provenance.json'))
    scale_zero=next((r for r in scale_control['summaries'] if r['scale']==0),None)
    if scale_zero:
        scale_j0=scale_zero['transport']+.01*scale_zero['preservation']
        positive_scales=[r for r in scale_control['summaries'] if r['scale']>0]
        if positive_scales:
            best=min(positive_scales,key=lambda r:r['transport']+.01*r['preservation'])
            best_change=best['transport']+.01*best['preservation']-scale_j0
            scale_control['derived_summary']=dict(original_lambda=.01,baseline_objective=scale_j0,
                improving_scales=[r['scale'] for r in positive_scales if r['transport']+.01*r['preservation']<scale_j0],
                best_training_objective_scale=best['scale'],best_training_objective_change=best_change,
                best_training_objective_fractional_change=best_change/scale_j0,
                best_training_score_change=best['mean_score_equal_prompts']-scale_zero['mean_score_equal_prompts'],
                caveat='Single initial saved Adam direction on four fixed training prompts. Best scale selected descriptively on the same training objective; no learned schedule, repeated-update test, or held-out selection.')
    sampler_control = dict(summary=read(sampler_source/'summary.json', {}),equivalence=read(sampler_source/'equivalence.json', []),complete=read(sampler_source/'complete.json'),partial=read(sampler_source/'partial.json'))
    trace_source=source.parent/'ot-adjoint-trace'
    adjoint_trace=dict(records=read(trace_source/'records.json',[]),complete=read(trace_source/'complete.json'),partial=read(trace_source/'partial.json'))
    adjoint_trace['independent_checks']=read(HERE/'adjoint-independent-checks.json',{})
    tail_source=source.parent/'ot-tail-control'
    tail_control=dict(provenance=read(tail_source/'provenance.json'),complete=read(tail_source/'complete.json'),partial=read(tail_source/'partial.json'),updates=[],scores={},gradient_summaries={})
    tail_control['amplification_checks']=read(HERE/'tail-amplification-checks.json',{})
    small_source=source.parent/'ot-small-step-control'
    small_control=dict(provenance=read(small_source/'provenance.json'),complete=read(small_source/'complete.json'),partial=read(small_source/'partial.json'),
                       initial_validation=read(small_source/'initial-validation.json'),first_step_displacement_comparison=read(small_source/'first-step-displacement-comparison.json'),updates=[],scores={},gradient_summaries={})
    small_control['independent_checks']=read(HERE/'small-step-independent-checks.json',{})
    small_control['amplification_checks']=read(HERE/'small-step-amplification-checks.json',{})
    small_control['optimizer_rounding_analysis']=read(HERE/'small-step3-optimizer-rounding.json',{})
    small_control['strict_optimizer_replay_failures']=[]
    for replay in small_control['independent_checks'].get('optimizer_replays',[]):
        checks=replay.get('original_strict_relative_reference_checks',{})
        failed=[k for k in ['displacement_passes','exp_avg_passes','exp_avg_sq_passes'] if checks.get(k) is False]
        if failed:
            small_control['strict_optimizer_replay_failures'].append(dict(label=replay['label'],failed_checks=failed,threshold=checks.get('threshold'),
                displacement_relative_l2_error=replay['displacement']['relative_l2'],maximum_absolute_parameter_error=replay['parameters']['maximum_absolute']))
            rounding_note=' Independent coordinate analysis localizes almost all error to two LoRA-A coordinates crossing FP32 rounding thresholds; checkpoint reproduction remains verified.' if small_control['optimizer_rounding_analysis'] else ''
            warnings.append(f'{replay["label"]}: CPU/GPU Adam replay fails the original strict reference check(s) {", ".join(failed)}. Displacement relative L2 error {replay["displacement"]["relative_l2"]:.6g} versus threshold {checks.get("threshold")}; maximum absolute parameter error {replay["parameters"]["maximum_absolute"]:.6g}. The failed criterion is retained.{rounding_note}')
    small_control['recovery']=dict(provenance=read(small_source/'resume-provenance.json'),validation=read(small_source/'resume-checkpoint-validation.json'),
                                  complete=read(small_source/'resume-complete.json'),partial=read(small_source/'resume-partial.json'),
                                  interrupted_session_ledger=read(HERE/'budget-ledger-second-spot.json'))
    small_control['recovery']['snapshot_metadata_sources']={}
    for key,filename in [('provenance','resume-provenance.json'),('validation','resume-checkpoint-validation.json')]:
        snapshot=HERE/'json-snapshots/ot-small-step-control'/filename
        if small_control['recovery'][key] is None and snapshot.exists():
            small_control['recovery'][key]=read(snapshot)
            small_control['recovery']['snapshot_metadata_sources'][key]=str(snapshot)
    sampler_effects=[]
    paired_groups=defaultdict(list)
    for row in sampler_control['summary'].get('paired_adapter_deltas', []):
        paired_groups[(row['arm'],row['resolution'],row['ddim_steps'])].append(row)
    for (arm,resolution,steps),rows in paired_groups.items():
        prompt_groups=defaultdict(list)
        for row in rows:prompt_groups[str(row['prompt_id'])].append(row['score_delta'])
        prompt_means={pid:mean(values) for pid,values in prompt_groups.items()}
        sampler_effects.append(dict(arm=arm,resolution=resolution,ddim_steps=steps,images=len(rows),prompts=len(prompt_groups),equal_prompt_gain=mean(prompt_means.values()),per_prompt_gain=prompt_means))
    sampler_control['derived_equal_prompt_effects']=sampler_effects
    manifest = provenance.get('teacher_manifest') or read(HERE/'data/teacher-manifest.json', {})
    evaluations = {}
    for path in sorted((source/'evaluations').glob('*.json')):
        value = read(path)
        if value:
            evaluations[value.get('label', path.stem)] = value
    scores = {}
    for label, value in evaluations.items():
        split = 'heldout-noise' if label.endswith('heldout-noise') else 'training'
        scores[label] = score_summary(value, evaluations.get('base-'+split), warnings)
    updates = []
    for path in sorted((source/'updates').glob('*.json')):
        row = read(path)
        if not row or row.get('event')!='update' or 'before' not in row or 'after' not in row:
            continue
        lam = row['preservation_weight']
        before, after = metric_summary(row['before'], lam), metric_summary(row['after'], lam)
        record = dict(label=row['label'], step=row['step'], preservation_weight=lam,
                      before=before, after=after,
                      changes={k:after[k]-before[k] for k in before},
                      raw_gradient_norm=row['raw_gradient_norm'], clipped_gradient_norm=row.get('clipped_gradient_norm'),
                      actual_parameter_update=row['actual_parameter_update'],
                      predicted_total_loss_change=row.get('predicted_total_loss_change'),
                      descent_update_cosine=row.get('descent_update_cosine'),
                      training_gain_this_update=mean(a-b for a,b in zip(row['after_prompt_scores'],row['before_prompt_scores'])),
                      before_prompt_scores=row['before_prompt_scores'], after_prompt_scores=row['after_prompt_scores'])
        if abs(after['total']-row['after']['total']) > 1e-5:
            warnings.append(f'{row["label"]}: reconstructed total differs from logged total.')
        updates.append(record)
    updates.sort(key=lambda r: (r['step'], -r['preservation_weight']))
    gradients = {}
    for path in sorted((source/'gradients').glob('*.json')):
        row = read(path)
        if row:
            gradients[row.get('label',path.stem)] = row
    tail_evaluations={}
    for path in sorted((tail_source/'evaluations').glob('*.json')):
        row=read(path)
        if row:tail_evaluations[row.get('label',path.stem)]=row
    for label,row in tail_evaluations.items():
        split='heldout-noise' if label.endswith('heldout-noise') else 'training'
        tail_control['scores'][label]=score_summary(row,evaluations.get('base-'+split),warnings)
    for path in sorted((tail_source/'updates').glob('*.json')):
        if path.name.endswith('-pending-evaluation.json'):continue
        row=read(path)
        if not row or row.get('event')!='update' or 'before' not in row or 'after' not in row:continue
        before,after=metric_summary(row['before'],.01),metric_summary(row['after'],.01)
        tail_control['updates'].append(dict(label=row['label'],step=row['step'],preservation_weight=.01,
            before=before,after=after,changes={k:after[k]-before[k] for k in before},
            raw_gradient_norm=row['raw_gradient_norm'],clipped_gradient_norm=row.get('clipped_gradient_norm'),
            actual_parameter_update=row['actual_parameter_update'],
            surrogate_gradient_dot_actual_delta=row['surrogate_gradient_dot_actual_delta'],
            prediction_caveat=row.get('prediction_caveat','Surrogate dot product, not the exact first-order prediction of the full-generation loss.'),
            full_forward_steps=row['full_forward_steps'],differentiated_steps=row['differentiated_steps']))
    tail_control['updates'].sort(key=lambda r:r['step'])
    for path in sorted((tail_source/'gradients').glob('*.json')):
        row=read(path)
        if row:tail_control['gradient_summaries'][row.get('label',path.stem)]={k:v for k,v in row.items() if k!='per_image'}
    for path in sorted((small_source/'evaluations').glob('*.json')):
        row=read(path)
        if not row:continue
        label=row.get('label',path.stem);split='heldout-noise' if label.endswith('heldout-noise') else 'training'
        small_control['scores'][label]=score_summary(row,evaluations.get('base-'+split),warnings)
    for path in sorted((small_source/'updates').glob('*.json')):
        if path.name.endswith('-pending-evaluation.json'):continue
        row=read(path)
        if not row or row.get('event')!='update' or 'before' not in row or 'after' not in row:continue
        before,after=metric_summary(row['before'],.01),metric_summary(row['after'],.01)
        small_control['updates'].append(dict(label=row['label'],step=row['step'],preservation_weight=.01,learning_rate=1e-8,
            before=before,after=after,changes={k:after[k]-before[k] for k in before},
            raw_gradient_norm=row['raw_gradient_norm'],clipped_gradient_norm=row.get('clipped_gradient_norm'),
            actual_parameter_update=row['actual_parameter_update'],
            predicted_total_loss_change=row.get('full_gradient_dot_actual_delta',row.get('predicted_total_loss_change')),
            full_forward_steps=row.get('full_forward_steps',10),differentiated_steps=row.get('differentiated_steps',10)))
    small_control['updates'].sort(key=lambda r:r['step'])
    for path in sorted((small_source/'gradients').glob('*.json')):
        row=read(path)
        if row:small_control['gradient_summaries'][row.get('label',path.stem)]={k:v for k,v in row.items() if k!='per_image'}
    components = gradients.get('shared-step2-components', {})
    g = components.get('global', {})
    component_diagnostics = []
    if g.get('norm', 0) > 0 and 'other_norm' in g:
        for lam in LAMBDAS:
            cosine = g.get('cosine')
            component_diagnostics.append(dict(preservation_weight=lam, transport_gradient_norm=g['norm'],
                unweighted_preservation_gradient_norm=g['other_norm'], weighted_preservation_gradient_norm=lam*g['other_norm'],
                weighted_preservation_to_transport_norm=lam*g['other_norm']/g['norm'],
                transport_preservation_cosine=cosine,
                transport_preservation_angle_degrees=math.degrees(math.acos(max(-1,min(1,cosine)))) if cosine is not None else None,
                combined_gradient_norm=math.sqrt(max(0,g['norm']**2+lam**2*g['other_norm']**2+2*lam*g['dot']))))
    primary_sequence=[r for r in updates if r['label']=='common-step1' or r['preservation_weight']==.01]
    full_tail_rows=[]
    for method,sequence,method_scores in [('Original OT: full gradient',primary_sequence,scores),('Tail-2 surrogate control',tail_control['updates'],tail_control['scores'])]:
        for row in sequence:
            if method.startswith('Original') and row['step']==2 and components:
                squared=[max(0,r['norm']**2+.01**2*r['other_norm']**2+2*.01*r['dot']) for r in components.get('per_image',[])]
                gd=next((r for r in components.get('combined_lambda_diagnostics',[]) if r['preservation_weight']==.01),{})
                coherence=gd.get('coherence');energy=sum(sorted(squared,reverse=True)[:5])/sum(squared) if sum(squared)>0 else None
            else:
                gd=(gradients if method.startswith('Original') else tail_control['gradient_summaries']).get(row['label'],{})
                coherence=gd.get('coherence');energy=gd.get('top5_image_gradient_energy_fraction')
            train=method_scores.get(row['label']+'-training',{});held=method_scores.get(row['label']+'-heldout-noise',{})
            full_tail_rows.append(dict(method=method,step=row['step'],label=row['label'],
                transport=row['after']['transport'],preservation=row['after']['preservation'],total=row['after']['transport']+.01*row['after']['preservation'],
                training_gain=train.get('equal_prompt_gain'),heldout_noise_gain=held.get('equal_prompt_gain'),
                raw_gradient_norm=row['raw_gradient_norm'],coherence=coherence,top5_image_gradient_energy_fraction=energy))
    tail_control['full_vs_tail_comparison']=full_tail_rows
    optimization_rows=list(full_tail_rows)
    for row in small_control['updates']:
        gd=small_control['gradient_summaries'].get(row['label'],{})
        train=small_control['scores'].get(row['label']+'-training',{});held=small_control['scores'].get(row['label']+'-heldout-noise',{})
        optimization_rows.append(dict(method='Full-10 small-step control',step=row['step'],label=row['label'],
            transport=row['after']['transport'],preservation=row['after']['preservation'],total=row['after']['total'],
            training_gain=train.get('equal_prompt_gain'),heldout_noise_gain=held.get('equal_prompt_gain'),
            raw_gradient_norm=row['raw_gradient_norm'],coherence=gd.get('coherence'),top5_image_gradient_energy_fraction=gd.get('top5_image_gradient_energy_fraction')))
    small_control['optimization_control_comparison']=optimization_rows
    final_arms = []
    for lam in LAMBDAS:
        arm = [r for r in updates if r['label'].startswith('lambda') and r['preservation_weight']==lam]
        if arm:
            last = max(arm,key=lambda r:r['step'])
            final_arms.append(dict(preservation_weight=lam, step=last['step'], label=last['label'],
                training=scores.get(last['label']+'-training'), heldout_noise=scores.get(last['label']+'-heldout-noise'),
                final_objective=last['after']))
    if len(final_arms) == 3 and len({r['step'] for r in final_arms}) > 1:
        warnings.append('Collected arms have unequal completed step counts; final values are provisional and not a fair final comparison.')
    fair_final = bool(complete and len(final_arms)==3 and len({r['step'] for r in final_arms})==1
                      and all('equal_prompt_gain' in (a.get(split) or {}) for a in final_arms for split in ['training','heldout_noise']))
    controls_complete=all(c.get('complete') for c in [scale_control,sampler_control,adjoint_trace,tail_control,small_control])
    status = (('PRIMARY AND OPTIONAL CONTROLS COMPLETE' if controls_complete else 'PRIMARY COMPARISON COMPLETE; OPTIONAL CONTROLS PENDING') if complete else 'RECOVERY IN PROGRESS' if recovery['provenance'] or str(budget.get('status','')).startswith('RECOVERY')
              else 'PARTIAL / INTERRUPTED' if partial else 'RUNNING OR NOT YET COLLECTED')
    if complete and not small_control['complete'] and (small_control['recovery']['provenance'] or small_control['recovery']['interrupted_session_ledger']):
        status='PRIMARY COMPARISON COMPLETE; SMALL-STEP CONTROL RECOVERY PENDING'
    conclusions = []
    common_update=next((r for r in updates if r['label']=='common-step1'),None)
    primary_final_summary=None
    if fair_final and common_update:
        primary_arm=next(r for r in final_arms if r['preservation_weight']==.01)
        initial_objective=common_update['before']['transport'];final_objective=primary_arm['final_objective']['total']
        primary_final_summary=dict(steps=primary_arm['step'],initial_objective=initial_objective,final_objective=final_objective,
            objective_change=final_objective-initial_objective,objective_fractional_change=final_objective/initial_objective-1,
            training_score_change=primary_arm['training']['equal_prompt_gain'],heldout_noise_score_change=primary_arm['heldout_noise']['equal_prompt_gain'])
        conclusions.append(f'Completed primary result: after {primary_arm["step"]} original-OT updates at λ=0.01, the fixed-batch objective increases from {initial_objective:.6f} to {final_objective:.6f} ({primary_final_summary["objective_fractional_change"]:+.2%}, worse). Equal-prompt PickScore changes are {primary_final_summary["training_score_change"]:+.6f} on training seeds and {primary_final_summary["heldout_noise_score_change"]:+.6f} on fresh noise for the same four prompts. This is a local optimization failure in this pilot, not a population estimate.')
    common_objectives=[]
    if common_update:
        for lam in LAMBDAS:
            before=metric_summary(common_update['before'],lam)
            after=metric_summary(common_update['after'],lam)
            common_objectives.append(dict(preservation_weight=lam,before=before,after=after,change=after['total']-before['total']))
        primary=common_objectives[0]
        conclusions.append(f'The shared first OT update changes transport from {common_update["before"]["transport"]:.6f} to {common_update["after"]["transport"]:.6f}; under the original λ=0.01 setting the full objective changes from {primary["before"]["total"]:.6f} to {primary["after"]["total"]:.6f}. Preservation and its gradient were zero before this update, so preservation-gradient conflict cannot explain this first failure.')
    if feature_oracle:
        oracle_means=feature_oracle['mean_values_equal_prompts']
        conclusions.append(f'On the same actual feature banks, a constructed unrestricted feature endpoint nearly eliminates transport and preservation while raising reconstructed nonlinear PickScore by {oracle_means["projected_teacher_endpoint_score_gain"]:.5f}. Initial OT descent aligns with the feature-space reward gradient (mean cosine {oracle_means["feature_ot_descent_reward_gradient_cosine"]:.5f}). This establishes a favorable feature-space direction and endpoint here, not a realizable image or attainable LoRA update.')
    if amplification.get('status')=='measured':
        ag=amplification['global']
        conclusions.append(f'Actual OT feature cotangents have top-five image energy share {ag["feature_top5_energy_fraction"]:.2%}, compared with {ag["parameter_top5_energy_fraction"]:.2%} after backpropagation into LoRA parameters. The measured directional amplification ratio has median {ag["directional_amplification"]["median"]:.1f} and maximum {ag["directional_amplification"]["max"]:.0f}. These are actual-cotangent ratios, not Jacobian operator norms.')
    if updates:
        increases = [r['label'] for r in updates if r['changes']['total'] > 0]
        predicted_descent_failures = [r['label'] for r in updates if r['changes']['total']>0 and (r['predicted_total_loss_change'] or 0)<0]
        conclusions.append(f'{len(increases)} of {len(updates)} recorded updates increase their own fixed-batch objective. This directly tests optimization of OT plus the arm’s preservation weight, not only image reward.')
        if predicted_descent_failures:
            conclusions.append(f'{len(predicted_descent_failures)} updates predict first-order descent but increase the measured objective: {", ".join(predicted_descent_failures)}. Finite-step nonlinearity and numerical conditioning remain possible explanations; this observation does not isolate either cause.')
    if component_diagnostics:
        c = next(r for r in component_diagnostics if r['preservation_weight']==.01)
        conclusions.append(f'At the shared second-step state, λ=0.01 gives weighted preservation/transport parameter-gradient norm ratio {c["weighted_preservation_to_transport_norm"]:.4g} and unweighted component cosine {fmt(c["transport_preservation_cosine"])}. This measures the component interaction directly; it cannot be inferred from scalar losses.')
    primary_components=next((r for r in component_predictions if r['lambda']==.01 and r['step']==2),None)
    if primary_components:
        predicted=primary_components['actual_adam_component_predictions'];observed=primary_components['observed_change']
        conclusions.append(f'For the original λ=0.01 second update, the actual Adam displacement predicts transport change {predicted["transport_change"]:.5f} and unweighted preservation change {predicted["preservation_change_unweighted"]:.5f}, but the measured changes are {observed["transport"]:.6f} and {observed["preservation"]:.5f}. The local component gradients are not opposed overall, yet preservation increases: the finite update does not realize its local prediction.')
    if fair_final:
        for arm in final_arms:
            train, held = arm['training'] or {}, arm['heldout_noise'] or {}
            conclusions.append(f'After {arm["step"]} updates, λ={arm["preservation_weight"]:g}: training PickScore change {fmt(train.get("equal_prompt_gain"))}; same-prompt held-out-noise change {fmt(held.get("equal_prompt_gain"))}. Each is an equal-weight mean of four prompt means.')
        original=next(a for a in final_arms if a['preservation_weight']==.01)
        unpreserved=next(a for a in final_arms if a['preservation_weight']==0)
        po,pu=original['final_objective']['preservation'],unpreserved['final_objective']['preservation']
        conclusions.append(f'The final preservation term is {po:.5f} for original λ=0.01 versus {pu:.5f} without preservation ({1-po/pu:.1%} lower). Thus the higher weight modestly limits final drift; the adverse ordering at step2 should not be generalized to every update. It still does not make the original combined objective descend.')
    elif not updates:
        conclusions.append('No update results are available yet. This report contains the protocol and verified teacher-data provenance only; outcome fields remain empty.')
    else:
        conclusions.append('The complete equal-step comparison is not yet collected. Intermediate results are descriptive and do not select a preferred preservation weight.')
    if scale_control['complete'] and scale_control.get('derived_summary'):
        sd=scale_control['derived_summary']
        conclusions.append(f'The completed initial-update scale control finds descent for original λ=0.01 only at α={", ".join(f"{v:g}" for v in sd["improving_scales"])} among tested nonzero scales. The best measured training-objective value occurs at α={sd["best_training_objective_scale"]:g}: ΔJ={sd["best_training_objective_change"]:+.8f} ({sd["best_training_objective_fractional_change"]:+.4%}) and training PickScore {sd["best_training_score_change"]:+.6f}. This is a small local improvement for one saved direction, selected on its training batch; it does not validate a learning-rate schedule or generalization.')
    if common_update and tail_control['updates']:
        first_tail=tail_control['updates'][0]
        conclusions.append(f'The first tail-two-gradient update lowers raw gradient norm from {common_update["raw_gradient_norm"]:.5g} to {first_tail["raw_gradient_norm"]:.5g}, but the Adam displacement norm changes by only {first_tail["actual_parameter_update"]["norm"]/common_update["actual_parameter_update"]["norm"]-1:+.2%}. Its measured full objective changes by {first_tail["changes"]["total"]:+.6f}. Smaller raw gradients alone do not establish a smaller parameter step or successful optimization.')
    for control,method in [(tail_control,'Tail-two surrogate, lr=1e-5'),(small_control,'Full-ten gradient, lr=1e-8')]:
        if control['updates'] and common_update:
            last=control['updates'][-1];train=control['scores'].get(last['label']+'-training',{});held=control['scores'].get(last['label']+'-heldout-noise',{})
            description='completed control' if control['complete'] else 'partial control; final comparison pending'
            initial=common_update['before']['transport'];delta=last['after']['total']-initial
            control['final_summary']=dict(completed=bool(control['complete']),steps=last['step'],initial_objective=initial,final_objective=last['after']['total'],
                objective_change=delta,objective_fractional_change=delta/initial,
                objective_descending_updates=sum(r['changes']['total']<0 for r in control['updates']),
                training_score_change=train.get('equal_prompt_gain'),heldout_noise_score_change=held.get('equal_prompt_gain'))
            control_caveat='The 1e-8 learning rate was selected from the training-only scale probe.' if control is small_control else 'The tail derivative is a biased surrogate for the full loss.'
            descending=control['final_summary']['objective_descending_updates']
            conclusions.append(f'{method} ({description}): after {last["step"]} updates, objective change versus initialization {delta:+.7f} ({delta/initial:+.2%}); training score change {fmt(train.get("equal_prompt_gain"))}; same-prompt new-noise change {fmt(held.get("equal_prompt_gain"))}. {descending} of {len(control["updates"])} evaluated updates decrease the objective. {control_caveat} These four training prompts do not establish unseen-prompt quality.')
    if tail_control['complete'] and tail_control.get('final_summary') and primary_final_summary:
        tf=tail_control['final_summary']
        conclusions.append(f'Truncation reduces the three-update objective increase from {primary_final_summary["objective_fractional_change"]:+.2%} to {tf["objective_fractional_change"]:+.2%}, but {tf["objective_descending_updates"]} of {tf["steps"]} tail-control updates reduce the actual objective. The objective still ends worse than initialization and new-noise score falls. This is reduced optimization damage, not a successful fix.')
    if small_control['complete'] and small_control.get('final_summary'):
        sf=small_control['final_summary']
        conclusions.append(f'The smaller-step control ends {sf["objective_fractional_change"]:+.4%} relative to the initial objective, but only {sf["objective_descending_updates"]} of {sf["steps"]} updates descend. Its tiny endpoint gains do not establish sustained reliable optimization or a practical preference-learning improvement. A strict CPU/GPU optimizer-replay discrepancy is disclosed separately; deterministic checkpoint reproduction does not remove FP32 conditioning concerns.')
    tail_amp=tail_control['amplification_checks']
    if tail_amp.get('steps'):
        initial_amp,last_amp=tail_amp['steps'][0],tail_amp['steps'][-1]
        conclusions.append(f'In the tail control, top-five feature-cotangent energy stays near {initial_amp["feature_total"]["top5_squared_norm_fraction"]:.1%}–{last_amp["feature_total"]["top5_squared_norm_fraction"]:.1%}, but top-five parameter-gradient energy reaches {last_amp["parameter_vjp"]["top5_squared_norm_fraction"]:.2%} by update {last_amp["step"]}. Concentration can return even with truncated backpropagation. Directional gain changes can reflect the backward map, the cotangent direction, or both; this does not isolate transport and preservation parameter gradients.')
    if sampler_control['complete'] and sampler_control['summary'].get('conditions'):
        sc={(r['arm'],r['resolution'],r['ddim_steps']):r for r in sampler_control['summary']['conditions']}
        if ('base',512,10) in sc and ('base',256,10) in sc:
            base_gain=sc[('base',512,10)]['mean_score_equal_prompts']-sc[('base',256,10)]['mean_score_equal_prompts']
            adapter_effect=next((r['equal_prompt_gain'] for r in sampler_effects if r['arm']=='lambda0.01' and r['resolution']==512 and r['ddim_steps']==10),None)
            conclusions.append(f'The base 512px/10-step sampler gains {base_gain:+.5f} PickScore versus 256px/10 on these 16 seeds, but original OT adds {fmt(adapter_effect)} at 512px. Higher resolution improves visible structure; it does not establish better preference learning. The cat-astronaut examples still omit a recognizable cat despite higher scores. Cross-resolution noise shapes differ; adapter/base noise within 512px matches exactly.')
    final_optimization_comparison=[]
    for method,derivative,lr,summary in [
        ('Original OT (primary)','Full 10 steps',1e-5,primary_final_summary),
        ('Tail control','Biased last-2 surrogate',1e-5,tail_control.get('final_summary')),
        ('Small-step control','Full 10 steps',1e-8,small_control.get('final_summary'))]:
        if summary:
            final_optimization_comparison.append(dict(method=method,derivative=derivative,learning_rate=lr,
                completed=bool(fair_final) if method=='Original OT (primary)' else summary['completed'],
                **{k:summary[k] for k in ['steps','final_objective','objective_change','objective_fractional_change','training_score_change','heldout_noise_score_change']}))
    result = dict(status=status,generated_utc=datetime.now(timezone.utc).isoformat(),results_directory=str(source),
        fair_final_comparison=fair_final,primary_final_summary=primary_final_summary,complete=complete,partial=partial,runtime=runtime,geometry=geometry,local_geometry_check=local_geometry,interruption_recovery=recovery,
        teacher_data=dict(dataset=manifest.get('dataset'),revision=manifest.get('dataset_revision'),
                         source_manifest_sha256=manifest.get('source_manifest_sha256'),
                         image_count=manifest.get('total_images'),image_bytes=manifest.get('total_bytes'),
                         prompts=[dict(prompt_id=p['prompt_id'],prompt=p['prompt'],teacher_count=len(p['teacher_images'])) for p in manifest.get('prompts',[])]),
        scores=scores,updates=updates,final_arms=final_arms,component_diagnostics=component_diagnostics,
        common_step_objectives=common_objectives,initial_feature_to_parameter_amplification=amplification,free_feature_oracle=feature_oracle,adam_clipping_control=clipping_control,
        independent_component_predictions=component_predictions,independent_common_start_check=independent.get('step2_common_start'),optional_adjoint_trace=adjoint_trace,
        optional_tail_control=tail_control,optional_small_step_control=small_control,final_optimization_comparison=final_optimization_comparison,
        optional_step_scale=scale_control,optional_sampler_control=sampler_control,
        gradient_summaries={name:{**{k:v for k,v in value.items() if k!='per_image'},
            'five_largest_image_gradients':sorted(value.get('per_image',[]), key=lambda r:r['norm'], reverse=True)[:5]}
            for name,value in gradients.items()},
        conclusions=conclusions,caveats=CAVEATS,warnings=warnings,budget_ledger=budget,baseline_visual_review=visual_review,sampler_visual_review=sampler_visual_review,
        sources_sha256={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.json') if p.is_file()})
    (HERE/'ot-gpu-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2,2,figsize=(12,8.5),layout='constrained')
    for ax, split, title in zip(axes[0], ['training','heldout-noise'], ['Fixed training seeds','New noise, same four training prompts']):
        plotted = False
        if 'base-'+split in scores:
            for lam,color in zip(LAMBDAS,COLORS):
                points = [(0,0)]
                common = scores.get('common-step1-'+split)
                if common and 'equal_prompt_gain' in common:
                    points.append((1,common['equal_prompt_gain']))
                for step in [2,3]:
                    row = scores.get(f'lambda{lam:g}-step{step}-{split}')
                    if row and 'equal_prompt_gain' in row:
                        points.append((step,row['equal_prompt_gain']))
                ax.plot(*zip(*points),marker='o',label=f'λ={lam:g}'+(' (original)' if lam==.01 else ' (ablation)'),color=color);plotted=True
        if not plotted:
            ax.text(.5,.5,'Awaiting scored images',ha='center',transform=ax.transAxes)
        ax.axhline(0,color='#999',lw=.7);ax.set(title=title,xlabel='Completed Adam updates',ylabel='Equal-prompt PickScore change',xticks=[0,1,2,3])
        if plotted:ax.legend(frameon=False)
    objective_ax = axes[1,0]
    common = next((r for r in updates if r['label']=='common-step1'),None)
    if common:
        for lam,color in zip(LAMBDAS,COLORS):
            initial = common['before']['transport']
            points=[(0,0),(1,common['after']['transport']+lam*common['after']['preservation']-initial)]
            for row in updates:
                if row['label'].startswith('lambda') and row['preservation_weight']==lam:
                    points.append((row['step'],row['after']['total']-initial))
            objective_ax.plot(*zip(*points),marker='o',color=color,label=f'λ={lam:g}'+(' (original)' if lam==.01 else ' (ablation)'))
        objective_ax.legend(frameon=False)
    else:objective_ax.text(.5,.5,'Awaiting objective measurements',ha='center',transform=objective_ax.transAxes)
    objective_ax.axhline(0,color='#999',lw=.7);objective_ax.set(title='Fixed-batch objective change (lower is better)',xlabel='Completed Adam updates',ylabel='Δ [transport + λ preservation]',xticks=[0,1,2,3])
    ga=axes[1,1]
    if component_diagnostics:
        values=[r['weighted_preservation_to_transport_norm'] for r in component_diagnostics]
        ga.bar(range(3),values,color=COLORS);ga.set_xticks(range(3),[f'λ={v:g}' for v in LAMBDAS]);ga.axhline(1,color='#999',ls='--',lw=.8)
        ga.text(.98,.98,f'gT/gP cosine: {fmt(g.get("cosine"),4)}\nTransport coherence: {fmt(components.get("coherence"),4)}',ha='right',va='top',transform=ga.transAxes)
    else:ga.text(.5,.5,'Awaiting shared component gradients',ha='center',transform=ga.transAxes)
    ga.set(title='Measured parameter-gradient balance at step 2',ylabel='‖λ gP‖ / ‖gT‖')
    fig.suptitle('Our OT method: original λ=0.01 versus preservation ablations\nFour training prompts • fresh pilot geometry • full ragged OT counts',fontsize=13)
    chart=HERE/'ot-gpu-comparison.png';fig.savefig(chart,dpi=180);plt.close(fig)

    amplification_chart=None
    if amplification.get('status')=='measured':
        rows=amplification['per_image'];ag=amplification['global']
        fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        for pid in sorted({r['prompt_id'] for r in rows}):
            group=[r for r in rows if r['prompt_id']==pid]
            axs[0].scatter([r['feature_cotangent_norm'] for r in group],[r['parameter_vjp_norm'] for r in group],label=f'Prompt {pid}',alpha=.75,s=24)
        axs[0].set(xscale='log',yscale='log',xlabel='Actual OT feature-cotangent norm ‖v‖',ylabel='Parameter-gradient norm ‖Jᵀv‖',title='Same 100 image directions before/after backprop')
        axs[0].legend(frameon=False,fontsize=8)
        axs[1].bar(['Feature cotangents','Parameter gradients'],[100*ag['feature_top5_energy_fraction'],100*ag['parameter_top5_energy_fraction']],color=['#34885b','#2869ad'])
        axs[1].set(ylabel='Top-five share of summed squared norms (%)',ylim=(0,100),title='Backpropagation concentrates gradient energy')
        fig.suptitle('Initial OT gradient: preservation gradient is exactly zero',fontsize=13)
        amplification_chart=HERE/'ot-directional-amplification.png';fig.savefig(amplification_chart,dpi=180);plt.close(fig)

    adjoint_chart=None
    if adjoint_trace['records']:
        fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
        ax.axvspan(0,8,color='#c27118',alpha=.08,label='First eight denoising steps')
        ax.axvspan(8,10,color='#34885b',alpha=.10,label='Last two denoising steps')
        trace_colors=['#2869ad','#c27118','#7e5497','#34885b']
        for row,color in zip(adjoint_trace['records'],trace_colors):
            steps=sorted(row['denoising_adjoint_ratios'],key=lambda r:r['step'])
            values=[r['input_adjoint_l2'] for r in steps]+[steps[-1]['output_adjoint_l2']]
            reason=', '.join(row['selection_reasons']).replace('_',' ')
            ax.plot(range(len(values)),values,marker='o',ms=4,color=color,label=f'{reason}: prompt {row["prompt_id"]}, sample {row["sample"]}')
        ax.set(yscale='log',xlim=(-.15,10.15),xticks=range(11),xlabel='Forward denoising boundary (0 = initial noise; 10 = final latent)',ylabel=r'$\|\partial L_{\mathrm{OT}} / \partial z\|_2$  (logarithmic scale)')
        ax.annotate('',xy=(.04,1.025),xytext=(.96,1.025),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1.5,color='#333'))
        ax.text(.5,1.045,'Backward propagation runs right → left',ha='center',transform=ax.transAxes)
        ax.legend(frameon=False,fontsize=9,loc='upper right')
        ax.grid(axis='y',which='major',alpha=.2)
        fig.suptitle('Actual OT latent adjoints: amplification is concentrated in early denoising\nFour gradient-selected cases; actual-direction norms, not operator norms',fontsize=13)
        adjoint_chart=HERE/'ot-latent-adjoint-trace.png';fig.savefig(adjoint_chart,dpi=180);plt.close(fig)

    component_chart=None
    if component_predictions:
        fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
        x=np.arange(len(component_predictions));labels=[f'λ={r["lambda"]:g}\nstep {r["step"]}'+('\n(original)' if r['lambda']==.01 else '\n(ablation)') for r in component_predictions]
        for ax,pkey,okey,title in zip(axs,['transport_change','preservation_change_unweighted'],['transport','preservation'],['Transport T','Unweighted preservation P']):
            predicted=[r['actual_adam_component_predictions'][pkey] for r in component_predictions]
            observed=[r['observed_change'][okey] for r in component_predictions]
            pb=ax.bar(x-.18,predicted,.36,color='#2869ad',label='First-order prediction g·Δθ')
            ob=ax.bar(x+.18,observed,.36,color='#c27118',label='Measured after − before')
            ax.bar_label(pb,labels=[f'{v:+.4g}' for v in predicted],padding=3,fontsize=9)
            ax.bar_label(ob,labels=[f'{v:+.4g}' for v in observed],padding=3,fontsize=9)
            ax.axhline(0,color='#777',lw=.8);ax.set_xticks(x,labels);ax.set(title=title,ylabel='Change in objective component')
            ax.margins(y=.22);ax.legend(frameon=False,fontsize=8,loc='lower right')
        fig.suptitle('Same shared state, actual saved Adam displacements\nFirst-order component predictions versus measured finite updates',fontsize=13)
        component_chart=HERE/'ot-component-predictions.png';fig.savefig(component_chart,dpi=180);plt.close(fig)

    scale_chart=None
    scale_rows=scale_control['summaries'];zero=next((r for r in scale_rows if r['scale']==0),None)
    positive=sorted([r for r in scale_rows if r['scale']>0],key=lambda r:r['scale'])
    if zero and positive:
        fig,axs=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
        for lam,color in zip(LAMBDAS,COLORS):
            baseline=zero['transport']+lam*zero['preservation']
            axs[0].plot([r['scale'] for r in positive],[r['transport']+lam*r['preservation']-baseline for r in positive],marker='o',color=color,label=f'λ={lam:g}'+(' original' if lam==.01 else ' ablation'))
        axs[0].set(ylabel='Measured ΔJ (symmetric log scale)',title='Original objective descends only at small scales',yscale='symlog')
        axs[0].set_yscale('symlog',linthresh=1e-4);axs[0].legend(frameon=False,fontsize=8)
        axs[1].plot([r['scale'] for r in positive],[r['transport']-zero['transport'] for r in positive],marker='o',color='#2869ad',label='Measured transport change')
        axs[1].plot([r['scale'] for r in positive],[r['predicted_transport_change'] for r in positive],marker='.',ls='--',color='#915895',label='Full-gradient first-order prediction')
        axs[1].set(ylabel='Δ transport (symmetric log scale)',title='Prediction becomes unreliable as the step grows')
        axs[1].set_yscale('symlog',linthresh=1e-4);axs[1].legend(frameon=False,fontsize=8,loc='lower left')
        axs[2].plot([r['scale'] for r in positive],[r['mean_score_equal_prompts']-zero['mean_score_equal_prompts'] for r in positive],marker='o',color='#2869ad')
        axs[2].set(ylabel='Equal-prompt training PickScore change',title='Single fixed training batch; no held-out selection')
        for ax in axs:
            ax.set(xscale='log',xlabel='Displacement scale α (positive values on log axis)')
            ax.axhline(0,color='#555',ls='--',lw=.8,label='α=0 reference')
        sd=scale_control['derived_summary']
        fig.suptitle(f'Actual initial Adam displacement scaled from {positive[0]["scale"]:g}× to {positive[-1]["scale"]:g}×; α=0 is the dashed horizontal reference\nLowest measured original objective at α={sd["best_training_objective_scale"]:g}: {sd["best_training_objective_fractional_change"]:+.4%} training-objective change',fontsize=12)
        scale_chart=HERE/'ot-step-scale-control.png';fig.savefig(scale_chart,dpi=180);plt.close(fig)

    tail_chart=None
    if tail_control['updates'] and common_update:
        fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        initial=common_update['before']['transport']
        for method,color in [('Original OT: full gradient','#2869ad'),('Tail-2 surrogate control','#a65c20')]:
            rows=sorted([r for r in full_tail_rows if r['method']==method],key=lambda r:r['step'])
            for ax,key,title,ylabel,baseline in [(axs[0,0],'total','Actual full-forward objective','T + 0.01 P',initial),
                  (axs[0,1],'training_gain','Fixed training seeds','Equal-prompt PickScore change',0),
                  (axs[1,0],'heldout_noise_gain','New noise, same four prompts','Equal-prompt PickScore change',0)]:
                points=[(0,baseline)]+[(r['step'],r[key]) for r in rows if r[key] is not None]
                ax.plot(*zip(*points),marker='o',label=method,color=color)
                ax.set(title=title,xlabel='Completed Adam updates',ylabel=ylabel,xticks=[0,1,2,3])
                if baseline==0:ax.axhline(0,color='#999',lw=.7)
            axs[1,1].plot([r['step'] for r in rows],[r['raw_gradient_norm'] for r in rows],marker='o',label=method,color=color)
        axs[1,1].set(title='Raw parameter-gradient norm (different derivatives)',xlabel='Completed Adam updates',ylabel='Gradient L2 norm; logarithmic scale',yscale='log',xticks=[1,2,3])
        axs[0,0].legend(frameon=False,fontsize=8)
        fig.suptitle('Original OT versus proposed tail-2 gradient control, both λ=0.01\nSame full 10-step generation and all 100 training samples; tail gradient is biased',fontsize=12)
        tail_chart=HERE/'ot-full-vs-tail-control.png';fig.savefig(tail_chart,dpi=180);plt.close(fig)

    tail_concentration_chart=None
    if tail_amp.get('steps'):
        fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        ts=tail_amp['steps'];xs=[r['step'] for r in ts]
        axs[0].plot(xs,[100*r['feature_total']['top5_squared_norm_fraction'] for r in ts],marker='o',color='#34885b',label='Feature cotangents')
        axs[0].plot(xs,[100*r['parameter_vjp']['top5_squared_norm_fraction'] for r in ts],marker='o',color='#a65c20',label='Tail-2 parameter gradients')
        axs[0].set(title='All 100 images: concentration returns by update 3',xlabel='Gradient used for update',ylabel='Top-five share of summed squared norms (%)',xticks=xs,ylim=(0,100))
        axs[0].legend(frameon=False)
        trajectory=tail_amp.get('step3_largest_image_matched_trajectory',[])
        if trajectory:
            first=trajectory[0]
            for key,color,label in [('feature_total_norm','#34885b','Feature cotangent norm'),('parameter_vjp_norm','#a65c20','Tail-2 parameter VJP norm')]:
                axs[1].plot([r['step'] for r in trajectory],[r[key]/first[key] for r in trajectory],marker='o',color=color,label=label)
            axs[1].set(title=f'Final largest image: prompt {first["prompt_id"]}, sample {first["sample"]}',xlabel='Gradient used for update',ylabel='Norm / same-image initial norm (log scale)',yscale='log',xticks=xs)
            axs[1].legend(frameon=False)
        fig.suptitle('Truncating the gradient does not prevent concentration from returning in this pilot\nRight panel selects the largest step-3 parameter VJP; directional ratios are not operator norms',fontsize=12)
        tail_concentration_chart=HERE/'ot-tail-concentration.png';fig.savefig(tail_concentration_chart,dpi=180);plt.close(fig)

    optimization_chart=None
    if small_control['updates'] and common_update:
        fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        initial=common_update['before']['transport']
        for method,color,display in [('Original OT: full gradient','#2869ad','Original full-10, lr 1e−5'),('Tail-2 surrogate control','#a65c20','Tail-2 surrogate, lr 1e−5'),('Full-10 small-step control','#34885b','Full-10, lr 1e−8')]:
            rows=sorted([r for r in optimization_rows if r['method']==method],key=lambda r:r['step'])
            if not rows:continue
            for ax,key,title,ylabel,baseline in [(axs[0,0],'total','Actual full-forward objective','T + 0.01 P',initial),
                  (axs[0,1],'training_gain','Fixed training seeds','Equal-prompt PickScore change',0),
                  (axs[1,0],'heldout_noise_gain','New noise, same four training prompts','Equal-prompt PickScore change',0)]:
                points=[(0,baseline)]+[(r['step'],r[key]) for r in rows if r[key] is not None]
                ax.plot(*zip(*points),marker='o',label=display,color=color)
                ax.set(title=title,xlabel='Completed Adam updates',ylabel=ylabel,xticks=[0,1,2,3])
                if baseline==0:ax.axhline(0,color='#999',lw=.7)
            axs[1,1].plot([r['step'] for r in rows],[r['raw_gradient_norm'] for r in rows],marker='o',label=display,color=color)
        axs[1,1].set(title='Raw parameter-gradient norms',xlabel='Completed Adam updates',ylabel='Gradient L2 norm; logarithmic scale',yscale='log',xticks=[1,2,3])
        axs[0,0].legend(frameon=False,fontsize=8)
        small_status='completed' if small_control['complete'] else f'partial: {len(small_control["updates"])}/3 small-step updates collected'
        fig.suptitle(f'Original OT and two proposed optimization controls, all λ=0.01 ({small_status})\nSame full forward generation; tail derivative is biased; lr1e−8 selected on training objective',fontsize=12)
        optimization_chart=HERE/'ot-optimization-controls.png';fig.savefig(optimization_chart,dpi=180);plt.close(fig)

    blocks=[f'<h1>Our OT method: optimization diagnosis and tested controls</h1><p class="status">{esc(status)}</p>',
            '<p><strong>The primary arm is the original OT setting, λ = 0.01 with the full ten-step gradient and learning rate 1e−5.</strong> The table compares this arm with two separate optimization controls using the same objective, teacher banks and fixed training noises. All use OT. Additional λ = 0.001 and λ = 0 preservation ablations are reported below. New-noise scores use the same four training prompts, not unseen prompts.</p>']
    if final_optimization_comparison:
        blocks.append('<h2>Original OT versus optimization controls</h2>'+table(['Method','Backward derivative','Learning rate','Evaluated updates','Status','Objective change from baseline','Training PickScore change','New-noise PickScore change'],[[r['method'],r['derivative'],r['learning_rate'],r['steps'],'complete' if r['completed'] else 'partial',f'{r["objective_fractional_change"]:+.4%}',f'{r["training_score_change"]:+.6f}' if r['training_score_change'] is not None else None,f'{r["heldout_noise_score_change"]:+.6f}' if r['heldout_noise_score_change'] is not None else None] for r in final_optimization_comparison]))
        blocks.append('<p class="muted">Lower objective is better. Small-step learning rate was chosen from the training-only scale sweep. A partial arm is not an equal-length final comparison; none of these four-prompt results establish population preference gains.</p>')
    blocks.append('<h2>What the collected evidence says</h2><ul>'+''.join(f'<li>{esc(x)}</li>' for x in conclusions)+'</ul>')
    if warnings:blocks.append('<div class="warning"><strong>Collection and numerical audit checks</strong><ul>'+''.join(f'<li>{esc(x)}</li>' for x in warnings)+'</ul></div>')
    if partial:blocks.append('<p class="warning">Partial run: '+esc(partial.get('phase'))+' — '+esc(partial.get('error'))+'</p>')
    if recovery['provenance'] or recovery['complete'] or str(budget.get('status','')).startswith('RECOVERY'):
        blocks.append('<h2>Interruption and checkpoint recovery</h2><p>The Spot VM was preempted during the original λ=0.01 arm’s third update. The six already completed update artifacts were collected. Recovery restores that arm’s full step2 parameter and Adam state, using the same saved geometry, teacher bank and noises; it does not substitute the step2 result for step3 or restart the other arms.</p>')
        rp=recovery['provenance'] or {};validation=rp.get('checkpoint_validation',{})
        if rp:
            blocks.append('<p>Restored checkpoint: <code>'+esc(rp.get('restored_from'))+'</code>. Protected original source artifacts: '+str(len(rp.get('protected_source_hashes',{})))+'. Validation tolerance: '+fmt(rp.get('validation_tolerance'))+'.</p>')
            blocks.append(table(['Restart validation','Measured value'],[[k,v] for k,v in validation.items()]))
            blocks.append('<p class="muted">Before executing the missing update, recovery must reproduce all 100 saved step2 image scores, prompt means, transport and preservation. Full step2 feature tensors were not persisted, so this is not an exact cross-restart feature-tensor equality check. Within the resumed run, graph-free features are separately checked against gradient replay.</p>')
        else:blocks.append('<p class="muted">Recovery execution and validation records have not yet been collected. The equal-step primary comparison remains incomplete.</p>')
        if recovery['complete']:
            blocks.append('<p>Recovery completed. Original artifacts unchanged: <strong>'+esc(recovery['complete'].get('all_original_artifacts_unchanged'))+'</strong>. The primary comparison now uses the resumed λ=0.01 step3 endpoint.</p>')
        if recovery['partial']:blocks.append('<p class="warning">'+esc(recovery['partial'])+'</p>')
    blocks.append('<img alt="Scientific charts of scores, objectives and measured component-gradient balance" src="data:image/png;base64,'+base64.b64encode(chart.read_bytes()).decode()+'">')
    if visual_review:
        blocks.append('<h2>Baseline visual audit before OT updates</h2><p>'+esc(visual_review['image_selection'])+'</p><ul>'+''.join(f'<li>{esc(x)}</li>' for x in visual_review['overall'])+'</ul>')
        blocks.append('<p class="muted">This subjective baseline audit makes no improvement claim. Visual variation across seeds is not the same as correct semantic diversity; the original low-resolution sampler already struggles with the requested scenes.</p>')
        blocks.append(table(['Original prompt ID','Observed baseline behavior'],[[p['prompt_id'],p['observation']] for p in visual_review['per_prompt']]))
        for figure in visual_review['figures']:
            path=HERE/figure
            if path.exists():
                blocks.append('<details><summary>'+esc(figure)+'</summary><img alt="Unadapted baseline images selected without scores" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"></details>')
    blocks.append('<h2>Latest collected scores</h2><p>Changes are relative to the corresponding unadapted baseline with exactly paired prompt IDs and seeds. Equal prompt weighting avoids over-weighting the 32-image bank. Before completion, these are intermediate endpoints. No confidence interval or population claim is made from four selected prompts.</p>')
    blocks.append(table(['λ','Updates','Training mean','Training change','New-noise mean','New-noise change','New-noise prompt wins'],[[a['preservation_weight'],a['step'],(a['training'] or {}).get('equal_prompt_mean'),(a['training'] or {}).get('equal_prompt_gain'),(a['heldout_noise'] or {}).get('equal_prompt_mean'),(a['heldout_noise'] or {}).get('equal_prompt_gain'),(a['heldout_noise'] or {}).get('prompt_win_fraction')] for a in final_arms]))
    per_prompt_rows=[]
    for arm in final_arms:
        for split in ['training','heldout_noise']:
            for pid,gain in ((arm.get(split) or {}).get('per_prompt_gain') or {}).items():
                per_prompt_rows.append([arm['preservation_weight'],arm['step'],split,pid,gain])
    blocks.append('<details><summary>Per-prompt final score changes</summary>'+table(['λ','Updates','Panel','Original prompt ID','PickScore change'],per_prompt_rows)+'</details>')
    blocks.append('<h2>Objective before and after every update</h2><p>T is Sinkhorn transport; P is unweighted complement preservation. Each arm minimizes T + λP. Values use the same fixed 100 training noises before and after the update. The common first update has P = 0 before it and is identical for all λ.</p>')
    blocks.append('<h3>Shared first update evaluated under each objective</h3>')
    blocks.append(table(['λ','Role','Objective before','Objective after','Change'],[[r['preservation_weight'],'Original OT' if r['preservation_weight']==.01 else 'Preservation ablation',r['before']['total'],r['after']['total'],r['change']] for r in common_objectives]))
    blocks.append('<p class="muted">The raw common-step1 record below uses λ=0 because its preservation gradient is zero. The table above evaluates that same endpoint under the original λ=0.01 objective as well.</p>')
    blocks.append(table(['Update','T before','T after','P before','P after','λP before','λP after','Total before','Total after','Δ total'],[[r['label'],r['before']['transport'],r['after']['transport'],r['before']['preservation'],r['after']['preservation'],r['before']['weighted_preservation'],r['after']['weighted_preservation'],r['before']['total'],r['after']['total'],r['changes']['total']] for r in updates]))
    blocks.append('<h2>Actual Adam displacement and first-order prediction</h2><p>Descent cosine is cos(Δθ, −g). The dot product g·Δθ predicts the first-order loss change. A negative prediction with a positive measured change demonstrates a failed finite update, without identifying whether curvature, gradient conditioning, or both caused it.</p>')
    blocks.append(table(['Update','Raw ‖g‖','Clipped ‖g‖','Actual ‖Δθ‖','Descent cosine','Predicted Δ loss','Measured Δ loss'],[[r['label'],r['raw_gradient_norm'],r['clipped_gradient_norm'],r['actual_parameter_update']['norm'],r['descent_update_cosine'],r['predicted_total_loss_change'],r['changes']['total']] for r in updates]))
    if clipping_control:
        cr=clipping_control['results'];reference=cr[0]
        blocks.append('<h3>CPU control: tighter clipping does not proportionally shrink this Adam step</h3><p>The actual initial OT gradient and exactly reconstructed initial parameters reproduce the GPU displacement with relative L2 error '+fmt(reference['actual_displacement_vs_gpu_recorded']['relative_l2_difference'])+'. At learning rate 10⁻⁵, tightening the global clip threshold from 1 to 0.1 or 0.01 shrinks the step norm only about 0.61% or 3.60%. Reducing learning rate tenfold shrinks the displacement tenfold. On this first step, Adam’s coordinate normalization largely cancels common gradient rescaling, up to its epsilon term.</p>')
        blocks.append(table(['Learning rate','Clip threshold','Clipped ‖g‖','Actual ‖Δθ‖','Norm / original step'],[[r['learning_rate'],r['global_clip_threshold'],r['clipped_gradient_norm'],r['actual_displacement_vs_cpu_original_settings']['norm'],r['actual_displacement_vs_cpu_original_settings']['norm_ratio_to_reference']] for r in cr]))
        blocks.append('<p class="muted">Optimizer mechanics only: no alternative image, transport, preservation or reward was evaluated by this CPU control. A smaller parameter displacement is not yet evidence of a better functional update.</p>')
    blocks.append('<h2>Separate CPU control: can the OT objective succeed in unrestricted feature space?</h2>')
    if feature_oracle:
        om=feature_oracle['mean_values_equal_prompts'];oracle_rows=feature_oracle['rows']
        blocks.append('<p><strong>This is an algebraic feature-space existence control, not image generation or model training.</strong> Using the same four prompts, all 100 actual teacher features, and the fresh pilot U, construct <code>x* = x₀ + (teacher − x₀) U Uᵀ</code>. Pairing uses stored bank order with no permutation search or reward selection. This matches the projected teacher bank while leaving the original complementary features intact.</p>')
        blocks.append(table(['Quantity','Equal-prompt result'],[['Baseline score',om['initial_score']],['Teacher score',om['teacher_score']],['Constructed free-feature score',om['projected_teacher_endpoint_score']],['Constructed feature score gain',om['projected_teacher_endpoint_score_gain']],['Constructed feature transport',om['projected_teacher_endpoint_transport']],['Constructed feature preservation',om['projected_teacher_endpoint_preservation']],['Initial OT-descent / reward-gradient cosine',om['feature_ot_descent_reward_gradient_cosine']]]))
        blocks.append(table(['Prompt','Images','Baseline score','Free-feature score','Free-feature gain','OT-descent / reward cosine'],[[r['prompt_id'],r['images'],r['initial_score'],r['projected_teacher_endpoint_score'],r['projected_teacher_endpoint_score_gain'],r['feature_ot_descent_reward_gradient_cosine']] for r in oracle_rows]))
        validation=[r['head_validation'] for r in oracle_rows]
        blocks.append('<p>The reconstructed nonlinear PickScore head is checked against saved teacher scores and gradients and independently against baseline scores. Maximum errors: teacher score '+fmt(max(r['teacher_max_abs_score_error'] for r in validation))+', relative teacher gradient '+fmt(max(r['teacher_max_relative_gradient_error'] for r in validation))+', baseline score '+fmt(max(r['independent_baseline_max_abs_score_error'] for r in validation))+'. Near-zero objective values include floating-point residuals.</p>')
        blocks.append('<p><strong>Interpretation:</strong> the metric is reward-aligned near these original features, and the two objective terms admit a joint favorable endpoint in unrestricted feature space. The actual first generator update nevertheless worsens transport. This supports investigating the generator Jacobian and finite Adam update rather than assuming no reward-improving feature direction exists. The constructed endpoint may lie outside the features realizable by images or this LoRA model; its displacement is not matched to the short GPU update budget.</p>')
        blocks.append('<p class="muted">The synthetic generator is a <strong>nonlinear velocity-prediction MLP</strong>, trained in all its weights, with direct vector outputs and an identity feature encoder. It has no classifier-free guidance, VAE or image encoder. This differs from SD1.5 epsilon prediction with CFG 7.5, rank-8 LoRA, VAE decoding and PickScore image features, and helps explain why synthetic feature-aligned updates can be easier to realize. It does not establish that geometry is sufficient in general or that the original 1000-prompt geometry would behave identically.</p>')
    else:blocks.append('<p class="muted">No free-feature control has been collected.</p>')
    blocks.append('<h2>Transport versus preservation gradients</h2><p>These component gradients are evaluated at the identical state after the shared first step. Preservation gradients are unweighted until λ is applied. Their angle measures opposition or alignment directly in LoRA parameter space.</p>')
    blocks.append(table(['λ','‖gT‖','‖gP‖','‖λgP‖ / ‖gT‖','cos(gT,gP)','Angle (degrees)','‖gT+λgP‖'],[[r['preservation_weight'],r['transport_gradient_norm'],r['unweighted_preservation_gradient_norm'],r['weighted_preservation_to_transport_norm'],r['transport_preservation_cosine'],r['transport_preservation_angle_degrees'],r['combined_gradient_norm']] for r in component_diagnostics]))
    if component_predictions:
        blocks.append('<h3>Does the actual Adam displacement improve each component as predicted?</h3><p>The CPU audit takes the exact dot products of separately saved transport and preservation gradients with each arm’s actual saved parameter displacement. These are Adam-update predictions, not hypothetical plain-gradient steps. All second-step arms begin from identical recorded features, objectives and scores.</p>')
        blocks.append(table(['Update','Predicted ΔT','Measured ΔT','Predicted ΔP','Measured ΔP','Measured Δ(T+λP)'],[[r['label'],r['actual_adam_component_predictions']['transport_change'],r['observed_change']['transport'],r['actual_adam_component_predictions']['preservation_change_unweighted'],r['observed_change']['preservation'],r['observed_change']['total']] for r in component_predictions]))
        if component_chart:blocks.append(embedded_image(component_chart,'Actual versus first-order transport and preservation changes'))
    blocks.append('<h2>Gradient concentration and cancellation</h2><p>Coherence = norm of the sum of per-image gradients / sum of their norms. Smaller values mean more cancellation. “Top five energy” is the fraction of the sum of squared per-image norms contributed by the five largest images; it is not an additive decomposition of the final update. For the shared component replay, these concentration statistics refer to transport gradients.</p>')
    if amplification_chart:
        ag=amplification['global']
        blocks.append('<h3>Where the initial gradient becomes concentrated</h3><p>The CPU audit recomputes actual OT feature cotangents from the exact saved feature bank, then pairs them with measured full-sampler GPU parameter VJPs. The ratio ‖Jᵀv‖ / ‖v‖ measures directional amplification for each actual OT cotangent. It is <strong>not</strong> a Jacobian operator norm, nor a unit-independent condition number. The change in concentration identifies that the feature-to-parameter map heavily reweights which images dominate.</p>')
        blocks.append(table(['Feature top-five energy','Parameter top-five energy','Median directional amplification','Maximum directional amplification','CPU minus GPU feature OT'],[[ag['feature_top5_energy_fraction'],ag['parameter_top5_energy_fraction'],ag['directional_amplification']['median'],ag['directional_amplification']['max'],amplification.get('cpu_minus_original_gpu_feature_transport')]]))
        blocks.append(embedded_image(amplification_chart,'Actual OT feature cotangent versus parameter gradient concentration'))
    blocks.append(table(['Gradient replay','‖summed gradient‖','Coherence','Top-five image energy','Maximum feature replay error','Replay seconds','Peak GPU GB'],[[name,r.get('global',{}).get('norm'),r.get('coherence'),r.get('top5_image_gradient_energy_fraction'),r.get('max_feature_replay_error'),r.get('seconds'),r.get('peak_gpu_gb')] for name,r in gradients.items()]))
    blocks.append('<details><summary>Per-prompt gradient diagnostics</summary>'+table(['Replay','Prompt','‖gT or combined‖','‖gP‖','cos(gT,gP)','Coherence','Largest norm fraction','Top-five energy'],[[name,p['prompt_id'],p.get('norm'),p.get('other_norm'),p.get('cosine'),p.get('coherence'),p.get('largest_image_norm_fraction'),p.get('top5_image_gradient_energy_fraction')] for name,r in gradients.items() for p in r.get('per_prompt',[])])+'</details>')
    blocks.append('<details><summary>Five largest individual image gradients in each replay</summary>'+table(['Replay','Prompt','Sample','Seed','‖gT or combined‖','‖gP‖','cos(gT,gP)'],[[name,p['prompt_id'],p['sample'],p['seed'],p['norm'],p.get('other_norm'),p.get('cosine')] for name,r in result['gradient_summaries'].items() for p in r['five_largest_image_gradients']])+'</details>')
    blocks.append('<h2>Optional control: trace actual OT gradients through the sampler</h2><p>Cases are selected from the initial parameter-gradient norms: global maximum, maximum for piano prompt 70, lower median, and minimum. These extremes and order statistics are <strong>not a representative four-image sample or full-batch alignment estimate</strong>. Each trace must reproduce its original feature tensor and parameter-gradient norm before interpretation.</p>')
    trace_records=adjoint_trace['records']
    if trace_records:
        blocks.append(table(['Prompt / sample','Selection','Validated','10-step latent adjoint ratio','VAE decode ratio','VAE + scaling ratio','Preprocessing ratio','PickScore encoder ratio','Feature OT / reward-loss cosine','Parameter OT / reward-loss cosine'],[[f'{r["prompt_id"]} / {r["sample"]}',', '.join(r['selection_reasons']),r['validated'],r['block_adjoint_ratios']['all_denoising'],r['block_adjoint_ratios']['vae_decode'],r['block_adjoint_ratios']['vae_and_image_scaling'],r['block_adjoint_ratios']['image_preprocessing'],r['block_adjoint_ratios']['pickscore_encoder'],r['ot_vs_negative_reward_feature_cotangent']['cosine'],r['ot_vs_negative_reward_parameter_gradient']['cosine']] for r in trace_records]))
        blocks.append('<p class="muted">Each block ratio is the input adjoint L2 norm divided by its output adjoint L2 norm for this actual OT direction. These are not operator norms, singular values or proofs of derivative correctness; different tensors also use different units. The negative-reward loss cotangent uses matching equal-prompt/within-prompt weighting. The denoising ratio concerns latent adjoints and is not itself the full accumulated LoRA-gradient amplification.</p>')
        if adjoint_chart:blocks.append(embedded_image(adjoint_chart,'Actual OT latent adjoint L2 norm at every denoising boundary, backward propagation right to left'))
        audited_cases=adjoint_trace['independent_checks'].get('cases',[])
        if audited_cases:
            blocks.append('<h3>Where the amplification occurs, and whether the finite update delivers its reward prediction</h3><p>The prefix-eight and tail-two ratios refer to the same actual OT direction. On these selected cases, the final two steps contract the latent adjoint while the earlier prefix amplifies it. A separate negative-reward VJP is paired with the actual first Adam displacement to compare the local individual-image score prediction with the measured same-seed score change. This is not the full-batch reward derivative.</p>')
            blocks.append(table(['Prompt / sample','Selection','First-eight adjoint ratio','Last-two adjoint ratio','OT / reward-loss parameter cosine','Predicted individual score change','Measured individual score change'],[[f'{r["prompt_id"]} / {r["sample"]}',', '.join(r['selection_reasons']),r['prefix_steps_0_through_7_adjoint_ratio'],r['last_two_steps_8_and_9_adjoint_ratio'],r['ot_vs_negative_reward_parameter_cosine'],r.get('initial_adam_direction_check',{}).get('predicted_unweighted_individual_score_change'),r.get('initial_adam_direction_check',{}).get('actual_unweighted_individual_score_change')] for r in audited_cases]))
            blocks.append('<p class="muted">Large local score predictions are not attainable-gain estimates. Their disagreement with actual changes shows failure of the local finite-step approximation on these cases. Selection by gradient magnitude prevents treating these four cases as population evidence or full-batch OT/reward alignment.</p>')
        blocks.append('<details><summary>Individual denoising-step adjoint ratios</summary>'+table(['Prompt / sample','Step','Timestep','Input/output adjoint ratio'],[[f'{r["prompt_id"]} / {r["sample"]}',s['step'],s['timestep'],s['input_to_output_adjoint_norm_ratio']] for r in trace_records for s in r['denoising_adjoint_ratios']])+'</details>')
        if adjoint_trace['complete']:blocks.append('<p>Trace complete: '+esc(json.dumps(adjoint_trace['complete']))+'</p>')
        if adjoint_trace['partial']:blocks.append('<p class="warning">'+esc(adjoint_trace['partial'])+'</p>')
    else:blocks.append('<p class="muted">Queued optional control; no adjoint-trace cases collected yet.</p>')
    blocks.append('<h2>Optional control: scale the actual initial Adam update</h2><p>This control evaluates θ₀ + α(θ₁ − θ₀) for α = 0, 0.0001, 0.001, 0.01, 0.1, 0.25, 0.5, 1 on all 100 fixed training noises. It uses the actual saved displacement, not a gradient surrogate. It does not retrain an adapter or select a scale using held-out images.</p>')
    if scale_rows:
        blocks.append('<p>Status: '+('complete, including baseline and original endpoint reproduction checks' if scale_control['complete'] else 'partially collected; endpoint reproduction not yet established')+'. Tiny differences can reflect perturbation-dependent FP32 rounding; exact-repeat determinism does not bound that error.</p>')
        if scale_control['complete'] and scale_control.get('derived_summary'):
            sd=scale_control['derived_summary']
            blocks.append('<p>Only α='+esc(', '.join(f'{v:g}' for v in sd['improving_scales']))+' improves the original λ=0.01 objective among tested nonzero scales. The lowest observed training objective is at α='+esc(sd['best_training_objective_scale'])+', with ΔJ='+esc(f'{sd["best_training_objective_change"]:+.8f}')+' ('+esc(f'{sd["best_training_objective_fractional_change"]:+.4%}')+') and PickScore '+esc(f'{sd["best_training_score_change"]:+.6f}')+'. This small result establishes local finite-step descent in the tested direction; the best scale was selected on that same training objective. It is not a tested learning-rate schedule, repeated-update result or generalization result.</p>')
        blocks.append(table(['α','Transport','Preservation','Original λ=.01 total','Δ original objective vs α=0','Δ training PickScore','Actual ‖Δθ‖','Predicted Δ transport','Seconds'],[[r['scale'],r['transport'],r['preservation'],r['transport']+.01*r['preservation'],r['transport']+.01*r['preservation']-(zero['transport']+.01*zero['preservation']) if zero else None,r['mean_score_equal_prompts']-zero['mean_score_equal_prompts'] if zero else None,r['actual_displacement_norm'],r['predicted_transport_change'],r['seconds']] for r in scale_rows]))
        if scale_chart:blocks.append(embedded_image(scale_chart,'Actual Adam displacement scale control with zero baseline handled separately'))
        scale_audit=scale_control['independent_checks']
        if scale_audit:
            blocks.append('<p class="muted">Independent checks confirm '+esc(len(scale_audit.get('records',[])))+' evaluated scales, unchanged primary-artifact hashes ('+esc(scale_audit.get('all_primary_artifact_hashes_match'))+'), exact baseline per-image scores ('+esc(scale_audit.get('baseline_per_image_scores_exactly_match_primary'))+'), baseline feature max error '+esc(scale_audit.get('baseline_features_max_abs_difference'))+', and original endpoint transport/preservation differences '+esc(scale_audit.get('primary_endpoint_transport_difference'))+' / '+esc(scale_audit.get('primary_endpoint_preservation_difference'))+'. The score table uses saved GPU summary reductions; recomputing equal-prompt means from individual records differs by at most a few millionths.</p>')
        if scale_control['partial']:blocks.append('<p class="warning">'+esc(scale_control['partial'])+'</p>')
    else:blocks.append('<p class="muted">Queued optional control; no results collected. No claim that smaller updates solve the failure.</p>')
    if scale_control['complete'] and scale_control['archived_attempt1']['partial']:
        blocks.append('<details><summary>Preserved first-attempt diagnostic failure and repair</summary><p>The first standalone scale-sweep attempt reproduced α=0, then failed at the next parameter copy because global gradient mode changed after the OT evaluation. The explicit no-gradient copy boundary was repaired and audited before this fresh retry. This was a scale-control harness failure, not a new failure in the primary OT training algorithm; primary results remain unchanged. The failed attempt is retained separately.</p><pre>'+esc(json.dumps(scale_control['archived_attempt1']['partial'],indent=2))+'</pre></details>')
    blocks.append('<h2>Proposed solution control: differentiate only the last two denoising steps</h2><p>The original full-gradient λ=0.01 arm remains primary. This separate control starts from the same original parameters and fresh Adam state, freezes the same pilot geometry, and performs three λ=0.01 updates with all 100 training images. Every forward generation still runs all ten denoising steps; the first eight are recomputed at current parameters and detached from the backward graph. Only the last two steps contribute to the <strong>biased surrogate parameter gradient</strong>.</p>')
    if tail_control['updates']:
        blocks.append('<p>Status: '+('completed' if tail_control['complete'] else 'partially collected; no completed-control conclusion yet')+'. Loss and score measurements always use full ten-step generation. New-noise evaluation remains on the same four training prompts; it cannot establish unseen-prompt quality.</p>')
        blocks.append(table(['Arm','Step','T after','P after','T + .01P after','Training score change','New-noise score change','Raw ‖g‖','Coherence','Top-five image energy'],[[r['method'],r['step'],r['transport'],r['preservation'],r['total'],r['training_gain'],r['heldout_noise_gain'],r['raw_gradient_norm'],r['coherence'],r['top5_image_gradient_energy_fraction']] for r in full_tail_rows]))
        if tail_chart:blocks.append(embedded_image(tail_chart,'Original full-gradient OT versus biased tail-two-step control'))
        blocks.append('<details><summary>Tail-control update components and surrogate diagnostics</summary>'+table(['Step','T before','T after','P before','P after','Total before','Total after','Actual ‖Δθ‖','g_tail · Δθ (surrogate only)'],[[r['step'],r['before']['transport'],r['after']['transport'],r['before']['preservation'],r['after']['preservation'],r['before']['total'],r['after']['total'],r['actual_parameter_update']['norm'],r['surrogate_gradient_dot_actual_delta']] for r in tail_control['updates']])+'</details>')
        blocks.append('<p class="muted">The dot product g_tail · Δθ is not the first-order derivative prediction for the complete generation loss. Differences between it and measured loss changes cannot be interpreted using the original full-gradient linearization test. Pending-checkpoint files without completed evaluations are excluded.</p>')
        if tail_amp.get('steps'):
            blocks.append('<h3>Truncation does not keep parameter-gradient concentration low</h3>'+table(['Update','Feature top-five energy','Parameter top-five energy','Parameter largest-image energy','Median directional gain','Maximum directional gain'],[[r['step'],r['feature_total']['top5_squared_norm_fraction'],r['parameter_vjp']['top5_squared_norm_fraction'],r['parameter_vjp']['top1_squared_norm_fraction'],r['directional_tail_amplification']['median'],r['directional_tail_amplification']['maximum']] for r in tail_amp['steps']]))
            if tail_concentration_chart:blocks.append(embedded_image(tail_concentration_chart,'Tail-two feature cotangent and parameter-gradient concentration across all three updates'))
            blocks.append('<p class="muted">'+esc(tail_amp['limits'])+' The displayed same-image trajectory is selected as the largest parameter VJP at step3, not as a representative sample.</p>')
        if tail_control['partial']:blocks.append('<p class="warning">'+esc(tail_control['partial'])+'</p>')
    else:blocks.append('<p class="muted">Queued proposed-solution control; no completed update evaluations collected. No success claim.</p>')
    blocks.append('<h2>Proposed solution control: retain the full gradient and reduce the learning rate</h2><p>This separate control keeps the original λ=0.01 objective and differentiates all ten denoising steps, with Adam learning rate 1e−8 instead of 1e−5. It starts from the same original parameters, fresh optimizer state, frozen pilot geometry, 100 fixed training images and 16 new-noise images. The rate was chosen from the <strong>training-objective</strong> scale sweep. The initial saved full gradient may be reused only after exact baseline feature and source checks; subsequent updates recompute the full gradient.</p>')
    sr=small_control['recovery']
    if sr['provenance'] or sr['interrupted_session_ledger']:
        blocks.append('<h3>Second interruption and small-step checkpoint recovery</h3><p>A second Spot preemption interrupted the small-step control after its completed first update. All completed primary, scale, sampler, trace, tail and small-step control artifacts were retained. Recovery restores the saved step1 parameters and Adam state and continues the predeclared updates2–3; it does not restart the comparison, refit geometry or select another rate.</p>')
        if sr['validation']:
            blocks.append('<p>Collected checkpoint validation:</p>'+table(['Check','Result'],list(sr['validation'].items())))
            if sr['snapshot_metadata_sources']:blocks.append('<p class="muted">Recovery metadata is currently read from the locally collected JSON snapshots while the full result archive is pending. No update result is inferred from these metadata files.</p>')
        else:blocks.append('<p class="muted">Checkpoint validation has not yet been collected. Continuation requires bitwise equality of all 100 saved feature vectors from step 1 and checks of the saved objective and per-image scores before any new update.</p>')
        if sr['complete']:blocks.append('<p>Recovery completion marker collected. Original completed artifacts remain protected by recorded hashes.</p>')
        else:blocks.append('<p class="muted">Recovery is pending or running; no completed result is inferred for the interrupted updates.</p>')
        if sr['partial']:blocks.append('<p class="warning">'+esc(sr['partial'])+'</p>')
    if small_control['updates']:
        blocks.append('<p>Status: '+('completed' if small_control['complete'] else 'partially collected; final equal-step comparison pending')+'. This tests repeated small updates after the one-direction scale sweep. It does not validate a general learning-rate schedule or unseen-prompt quality.</p>')
        blocks.append(table(['Method','Step','T after','P after','T + .01P after','Training score change','New-noise score change','Raw ‖g‖'],[[r['method'],r['step'],r['transport'],r['preservation'],r['total'],r['training_gain'],r['heldout_noise_gain'],r['raw_gradient_norm']] for r in optimization_rows]))
        if optimization_chart:blocks.append(embedded_image(optimization_chart,'Original full-gradient OT, tail-two surrogate and full-gradient smaller-learning-rate controls'))
        blocks.append('<details><summary>Full-gradient small-step component changes and predictions</summary>'+table(['Step','T before','T after','P before','P after','Total before','Total after','Actual ‖Δθ‖','Full-gradient g · Δθ'],[[r['step'],r['before']['transport'],r['after']['transport'],r['before']['preservation'],r['after']['preservation'],r['before']['total'],r['after']['total'],r['actual_parameter_update']['norm'],r['predicted_total_loss_change']] for r in small_control['updates']])+'</details>')
        blocks.append('<p class="muted">Here g · Δθ uses the full-generation gradient, unlike the tail-two surrogate. It remains a first-order prediction subject to curvature and FP32 conditioning; actual after-update objectives are the optimization test.</p>')
        small_amp=small_control['amplification_checks']
        if small_amp.get('steps'):
            blocks.append('<h3>Smaller steps still have concentrated full-sampler gradients</h3>'+table(['Update','Feature top-five energy','Parameter top-five energy','Largest-image parameter energy','Median directional gain','Maximum directional gain'],[[r['step'],r['feature_total']['top5_squared_norm_fraction'],r['parameter_vjp']['top5_squared_norm_fraction'],r['parameter_vjp']['top1_squared_norm_fraction'],r['directional_amplification']['median'],r['directional_amplification']['maximum']] for r in small_amp['steps']]))
            blocks.append('<p class="muted">The smaller learning rate directly limits the Adam displacement; it does not remove the measured concentration of full-sampler parameter gradients. '+esc(small_amp.get('caveat','Directional amplification ratios are not operator norms.'))+'</p>')
        small_failures=[r for r in small_control['updates'] if r['changes']['total']>0 and (r['predicted_total_loss_change'] or 0)<0]
        if small_failures:
            blocks.append('<p>Full-gradient predictions still fail to produce finite-step descent at update(s) '+esc(', '.join(str(r['step']) for r in small_failures))+'. For these updates, the predicted versus measured objective changes are '+esc('; '.join(f'step {r["step"]}: {r["predicted_total_loss_change"]:+.7g} versus {r["changes"]["total"]:+.7g}' for r in small_failures))+'. A smaller learning rate has not established reliable descent on every update.</p>')
        if small_control['initial_validation']:
            blocks.append('<details><summary>Initial source and exact baseline reproduction checks</summary><pre>'+esc(json.dumps(small_control['initial_validation'],indent=2))+'</pre></details>')
        small_audit=small_control['independent_checks']
        if small_audit:
            blocks.append('<p class="muted">Independent audit: primary source hashes match ('+esc(small_audit.get('primary_source_hashes_match'))+'); baseline features bitwise equal ('+esc(small_audit.get('baseline_features_independently_bitwise_equal'))+'); original parameters and empty Adam state match ('+esc(small_audit.get('initial_parameters_exact_and_adam_empty'))+'); reused first gradient exactly matches ('+esc(small_audit.get('first_reused_gradient_independently_exact'))+').</p>')
            blocks.append(table(['Update','CPU/GPU displacement relative L2 error','Maximum absolute parameter error','First-moment relative error','Second-moment relative error','Original strict replay checks'],[[r['label'],r['displacement']['relative_l2'],r['parameters']['maximum_absolute'],r['exp_avg']['relative_l2'],r['exp_avg_sq']['relative_l2'],json.dumps(r.get('original_strict_relative_reference_checks',{}))] for r in small_audit.get('optimizer_replays',[])]))
            if small_control['strict_optimizer_replay_failures']:
                blocks.append('<p class="warning">The strict optimizer-replay criterion failed for the update(s) listed above. Successful checkpoint reproduction and small absolute parameter errors do not make this a passed replay. The final control remains numerically delicate.</p>')
            rounding=small_control['optimizer_rounding_analysis']
            if rounding:
                ar=rounding['factor_groups']['A'];br=rounding['factor_groups']['B'];coordinate=rounding['largest_absolute_error_coordinate']
                blocks.append('<p>Independent saved-state analysis localizes '+esc(f'{ar["fraction_of_error_energy"]:.6%}')+' of squared replay error to '+esc(ar['coordinates_different'])+' LoRA-A coordinates. At the dominant coordinate (A ≈ '+esc(f'{coordinate["before"]:.7g}')+'), the GPU leaves the parameter unchanged while the CPU moves one adjacent FP32 spacing, '+esc(f'{coordinate["next_spacing_at_gpu"]:.7g}')+'. The saved moments place their ideal updates on opposite sides of the half-spacing rounding threshold by about 3–4×10⁻¹⁷. B-factor displacement relative error is '+esc(f'{br["relative_l2_delta_error"]:.5g}')+'. This explains the discrepancy as optimizer rounding; checkpoint integrity and the original failed strict flag are both retained.</p>')
                blocks.append('<details><summary>Optimizer rounding evidence</summary><pre>'+esc(json.dumps({'factor_groups':rounding['factor_groups'],'largest_absolute_error_coordinate':coordinate,'strict_failure_retained':rounding['strict_failure_retained']},indent=2))+'</pre></details>')
            objective_audits=[r for r in small_audit.get('updates',[]) if r.get('cpu_float64_frozen_feature_objective')]
            if objective_audits:
                blocks.append('<details><summary>Independent double-precision objective arithmetic on saved generated features</summary>'+table(['Update','Recorded GPU objective change','CPU float64 objective change'],[[r['step'],r['actual_change']['total'],r['cpu_float64_frozen_feature_objective']['change']['total']] for r in objective_audits])+'<p class="muted">This recalculates the feature-space objective using saved FP32-generated features and geometry. It checks loss arithmetic, not FP64 image generation or full-sampler derivative accuracy.</p></details>')
        if small_control['first_step_displacement_comparison']:
            blocks.append('<details><summary>Check against 0.001× the saved original first Adam displacement</summary><pre>'+esc(json.dumps(small_control['first_step_displacement_comparison'],indent=2))+'</pre></details>')
    else:blocks.append('<p class="muted">Queued control; no completed update evaluations collected. The first-step scale sweep is not substituted for a result from this repeated-update experiment.</p>')
    if small_control['partial']:blocks.append('<p class="warning">'+esc(small_control['partial'])+'</p>')
    blocks.append('<h2>Optional control: independent sampler equivalence and generation settings</h2><p>The custom sampler is first compared with the stock pipeline using identical latents, conditioning, scheduler and settings. Only a passing comparison permits the subsequent 256/10, 512/10 and 256/30 base-image sweep and optional adapter evaluation at 512/10. This checks forward implementation equivalence, not full-sampler derivative accuracy.</p>')
    equivalence=sampler_control['equivalence']
    if equivalence:
        blocks.append(table(['Prompt','Sample','Pixel maximum difference','Maximum latent difference','Passed','Custom PickScore','Stock PickScore'],[[r['prompt_id'],r['sample'],r['image_difference']['max_abs'],max(x['max_abs'] for x in r['latent_trajectory_differences']),r['passed'],r['custom_score'],r['stock_score']] for r in equivalence]))
    else:blocks.append('<p class="muted">Queued optional control; stock-pipeline equivalence has not yet been measured.</p>')
    conditions=sampler_control['summary'].get('conditions',[])
    if conditions:
        blocks.append(table(['Arm','Resolution','DDIM steps','Images','Equal-prompt score','Seconds/image'],[[r['arm'],r['resolution'],r['ddim_steps'],r['images'],r['mean_score_equal_prompts'],r['mean_seconds_per_image']] for r in conditions]))
        blocks.append(table(['OT arm','Resolution','DDIM steps','Prompt count','Paired images','Adapter minus base'],[[r['arm'],r['resolution'],r['ddim_steps'],r['prompts'],r['images'],r['equal_prompt_gain']] for r in sampler_effects]))
        blocks.append('<p class="muted">Same-prompt, same-seed comparisons across resolutions use different spatial noise shapes. A better base image does not demonstrate better OT preference learning, and no setting here establishes unseen-prompt benefit.</p>')
        if sampler_visual_review:
            blocks.append('<h3>Visual comparison: structure improves, prompt omissions remain</h3><p>'+esc(sampler_visual_review['scope'])+'</p>')
            blocks.append(table(['Prompt','Observed comparison'],[[r['prompt_id'],r['observation']] for r in sampler_visual_review['observations']]))
            blocks.append('<p>'+esc(sampler_visual_review['adapter_visual_observation'])+'</p>')
            blocks.append(table(['Base resolution','Steps','Mean score change vs256/10','Image-score wins','Images'],[[r['resolution'],r['ddim_steps'],r['mean_score_change_vs_256_10'],r['image_score_wins'],r['images']] for r in sampler_visual_review['base_score_comparisons']]))
            for figure in sampler_visual_review['figures']:
                path=HERE/figure
                if path.exists():blocks.append('<details><summary>'+esc(figure)+'</summary>'+embedded_image(path,'All four noise seeds for one prompt across generation settings and original OT adapter')+'</details>')
    if sampler_control['complete']:blocks.append('<p>Sampler-control completion: <code>'+esc(json.dumps(sampler_control['complete']))+'</code></p>')
    if sampler_control['partial']:blocks.append('<p class="warning">'+esc(sampler_control['partial'])+'</p>')
    blocks.append('<h2>Geometry and verified source data</h2><p>'+esc(geometry.get('geometry_scope','Fresh four-prompt geometry has not yet been collected.'))+'</p>')
    blocks.append(table(['Selected rank','Available numerical rank','Retained gradient energy'],[[geometry.get('rank'),geometry.get('available_numerical_rank'),geometry.get('retained_gradient_energy')]] if geometry else []))
    blocks.append(table(['Original train ID','Prompt','Actual teachers','Original-student geometry anchors','Local top-eigenvalue fraction','Local participation ratio'],[[p['prompt_id'],p['prompt'],len(p['teacher_images']),64-len(p['teacher_images']),geometry.get('local_top_trace_fractions',[None]*4)[i],geometry.get('local_participation_ratios',[None]*4)[i]] for i,p in enumerate(manifest.get('prompts',[]))]))
    blocks.append('<p class="muted">Local participation ratio is trace(Hc)² / Σ eigenvalue²; it is not entropy effective rank. A high retained energy on these four prompts does not establish coverage of other prompts. Every teacher JPEG matches both encoded and decoded-pixel hashes from the canonical scientific manifest.</p>')
    if local_geometry:
        blocks.append('<h3>Why each prompt metric is nearly rank one</h3><p>The local metric is an <em>uncentered</em> gradient second moment: Hc = μμᵀ + Cov(q), where q = Uᵀ∇r. On these four prompts, the mean-gradient outer product supplies over 99% of its trace. Thus adding anchors need not create many comparably strong reward directions. This is measured signal concentration, not evidence that the matrix was accidentally constructed from one image. The feature-space alignment and endpoint control above show useful reward directions despite this concentration; neither proves that weak directions are harmless globally.</p>')
        blocks.append(table(['Prompt','Mean-gradient trace fraction','Top-eigenvalue trace fraction','Participation ratio','Saved/recomputed Hc max error'],[[r['prompt_id'],r['mean_outer_product_trace_fraction'],r['top_eigenvalue_trace_fraction'],r['participation_ratio'],r['saved_hc_vs_recomputed_max_abs']] for r in local_geometry['rows']]))
    blocks.append('<h2>Scope and interpretation limits</h2><ul>'+''.join(f'<li>{esc(c)}</li>' for c in CAVEATS)+'</ul>')
    financial_keys=['budget_usd','status','previous_vm_disk_ip_estimate_usd','followup_vm_disk_ip_estimate_usd','combined_vm_disk_ip_estimate_usd','current_vm_disk_ip_estimate_usd','current_combined_vm_disk_ip_estimate_usd','total_vm_disk_ip_estimate_usd','vm_disk_ip_hourly_usd','vm_hourly_usd','current_spot_vm_hourly_usd','current_standard_vm_hourly_usd','compute_usd_per_hour','on_demand_compute_hourly_usd','boot_disk_hourly_usd','ipv4_hourly_usd','spot_ipv4_hourly_usd','standard_ipv4_hourly_usd','external_ipv4_usd_per_hour','max_hours','max_runtime_hours','max_runtime_vm_disk_ip_usd','creation_to_absence_hours','billing_verified','cost_scope']
    financial_ledger={k:budget[k] for k in financial_keys if k in budget}
    cleanup_keys=['deletion_verified_at_utc','external_ip_policy_restored','disposable_vm_and_disk_absent','diagnostic_firewalls_absent','temporary_project_ssh_key_removed','local_temporary_ssh_key_removed']
    cleanup_ledger={k:budget[k] for k in cleanup_keys if k in budget}
    cleanup_verified=(budget.get('status')=='COMPLETE_CLEANED_UP' and bool(budget.get('deletion_verified_at_utc')) and budget.get('external_ip_policy_restored')=='DENY' and all(budget.get(k) is True for k in cleanup_keys[2:]))
    blocks.append('<h2>Recorded budget and run status</h2><p>Selected financial fields from the ledger are shown below; obsolete VM identities are omitted. Cost estimates are not verified bills. The cumulative estimate excludes transfer and tax unless the ledger states otherwise.</p><pre>'+esc(json.dumps(financial_ledger,indent=2))+'</pre>')
    if cleanup_verified:
        blocks.append('<p>Cleanup is recorded as verified at '+esc(budget['deletion_verified_at_utc'])+': the disposable VM and disk are absent, diagnostic firewall rules and temporary SSH keys are removed, and the external-IP restriction is restored to DENY. This resource verification does not verify the final bill.</p>')
    else:
        blocks.append('<p class="muted">Cleanup is not yet verified by all required ledger fields. Runtime limits and cost estimates do not establish that resources have been deleted.</p>')
    if cleanup_ledger:blocks.append('<pre>'+esc(json.dumps(cleanup_ledger,indent=2))+'</pre>')
    blocks.append('<h2>Reproducibility</h2><p>Adjacent artifacts: <code>ot-gpu-summary.json</code> contains all derived numbers and source JSON hashes; <code>ot-gpu-comparison.png</code> is the standalone figure. Run <code>build_report.py</code> again after collection to refresh partial results. Original result JSON files are never modified.</p><p class="muted">Generated '+esc(result['generated_utc'])+'</p>')
    document='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Actual OT GPU comparison</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#202b36;background:#fafaf8;margin:0}main{max-width:1200px;margin:32px auto;padding:0 24px 60px}h1{font-size:32px}h2{margin-top:34px;font-size:23px}p,li{max-width:1000px}.status{font-weight:700;color:#2869ad}.muted{color:#596773}.warning{background:#fff2d8;border-left:4px solid #b87512;padding:12px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;border-bottom:1px solid #dce2e6;padding:9px;vertical-align:top}th{background:#eaf0f4}img{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#eaf0f4;padding:16px;font-size:13px}summary{cursor:pointer;padding:12px 0;font-weight:600}code{font-size:.9em}</style><main>'+''.join(blocks)+'</main></html>'
    (HERE/'ot-gpu-report.html').write_text(document)
    print(json.dumps(dict(status=status,updates=len(updates),evaluations=len(scores),final_arms=len(final_arms),warnings=warnings,report=str(HERE/'ot-gpu-report.html')),indent=2))


if __name__ == '__main__':
    main()
