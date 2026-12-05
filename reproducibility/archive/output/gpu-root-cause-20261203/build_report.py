"""Rebuild the GPU root-cause report from complete or partial collected artifacts.

Usage: MPLCONFIGDIR=/private/tmp/pickscore-matplotlib \
  /private/tmp/pickscore-review-dec03/bin/python output/gpu-root-cause-20261203/build_report.py
No network or GPU required. Raw result files are never modified.
"""
import base64
import collections
import datetime
import html
import json
import math
import os
from pathlib import Path
import statistics
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/pickscore-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'collected/results'
WARNINGS=[]

def load(path,default=None):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default
    except (json.JSONDecodeError,OSError) as exc:
        WARNINGS.append(f'{path.relative_to(HERE)}: {type(exc).__name__}');return default

def mean(values):
    values=list(values);return statistics.mean(values) if values else None

def fmt(value,digits=4):
    if value is None:return 'pending'
    if isinstance(value,bool):return 'yes' if value else 'no'
    if isinstance(value,(float,int)):return f'{value:.{digits}g}'
    return str(value)

def escape(value):return html.escape(str(value))

def table(headers,rows):
    if not rows:return '<p class="pending">Results pending.</p>'
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def pending(ax,message):
    ax.text(.5,.5,message,ha='center',va='center',transform=ax.transAxes,wrap=True,color='#667786');ax.set_xticks([]);ax.set_yticks([])

def paired_cfg(records):
    lookup={(r['arm'],r['guidance'],r['mode'],r['pid'],r['seed']):r for r in records}
    output=[]
    groups=sorted({(r['arm'],r['guidance'],r['mode']) for r in records if r['arm']!='base' and r['mode']!='standard'})
    for arm,guidance,mode in groups:
        matched=[]
        for r in records:
            if (r['arm'],r['guidance'],r['mode'])!=(arm,guidance,mode):continue
            old=lookup.get((arm,guidance,'standard',r['pid'],r['seed']))
            if old:matched.append(dict(pid=r['pid'],seed=r['seed'],delta=r['score']-old['score']))
        if matched:
            prompts={pid:mean(x['delta'] for x in matched if x['pid']==pid) for pid in sorted({r['pid'] for r in matched})}
            output.append(dict(arm=arm,guidance=guidance,mode=mode,images=len(matched),mean_delta=mean(r['delta'] for r in matched),per_prompt_delta=prompts,win_fraction=mean(r['delta']>0 for r in matched),complete_panel=len(matched)==16 and len(prompts)==4))
    return output

def summarize_adam(records,baseline):
    held_base={(r['pid'],r['seed'],r['split']):r['score'] for r in baseline.get('heldout',[])}
    train_base=mean(r['score'] for r in baseline.get('train',[]))
    output=[]
    for r in records:
        deltas=collections.defaultdict(list)
        for q in r.get('heldout',[]):
            key=(q['pid'],q['seed'],q['split'])
            if key in held_base:deltas[q['split']].append(q['score']-held_base[key])
        output.append(dict(arm=r['arm'],step=r['step'],train_gain_from_baseline=None if train_base is None else r['score_after']-train_base,
            heldout_gain={k:mean(v) for k,v in deltas.items()},accepted_alpha=r['accepted_alpha'],actual_training_gain=r['actual_training_gain'],
            raw_gradient_norm=r['raw_gradient_norm'],proposed_displacement=r['proposed_adam_displacement_l2'],accepted_displacement=r['accepted_displacement_l2'],
            candidate_evaluations=len(r.get('candidates',[])),candidate_training_images=sum(len(c.get('train',[])) for c in r.get('candidates',[])),
            seconds=r['seconds']))
    return output

def final_adam_panels(records,baseline,completion):
    """Describe matched endpoint panels without treating images as independent prompts."""
    base_rows=baseline.get('train',[])+baseline.get('heldout',[])
    reference={(r['pid'],r['seed'],r['split']):r['score'] for r in base_rows}
    panels=[]
    for arm in ['plain_adam','backtracked_adam']:
        rs=sorted([r for r in records if r['arm']==arm],key=lambda r:r['step'])
        if not rs:continue
        last=rs[-1];expected=(completion or {}).get('steps_per_arm')
        is_final=bool(completion and expected is not None and last['step']==expected)
        endpoint=last.get('train',[])+last.get('heldout',[])
        for split in ['train','seen_prompt_new_seed','new_prompt_new_seed']:
            matched=[r for r in endpoint if r['split']==split and (r['pid'],r['seed'],r['split']) in reference]
            if not matched:continue
            deltas=[r['score']-reference[r['pid'],r['seed'],r['split']] for r in matched]
            per_prompt={pid:mean(r['score']-reference[r['pid'],r['seed'],r['split']] for r in matched if r['pid']==pid) for pid in sorted({r['pid'] for r in matched})}
            panels.append(dict(arm=arm,step=last['step'],panel=split,final=is_final,images=len(matched),prompts=len(per_prompt),
                baseline_mean=mean(reference[r['pid'],r['seed'],r['split']] for r in matched),endpoint_mean=mean(r['score'] for r in matched),
                mean_change=mean(deltas),median_change=statistics.median(deltas),win_fraction=mean(x>0 for x in deltas),per_prompt_change=per_prompt,
                image_deltas=[dict(pid=r['pid'],seed=r['seed'],delta=d) for r,d in zip(matched,deltas)],
                selected_on_panel=split=='train'))
    return panels

def initial_proposal_checks(records):
    """Check recorded scalar/score equality while arms still share their history."""
    by_arm={arm:{r['step']:r for r in records if r['arm']==arm} for arm in ['plain_adam','backtracked_adam']}
    checks=[]
    for step in sorted(set(by_arm['plain_adam']) & set(by_arm['backtracked_adam'])):
        a,b=by_arm['plain_adam'][step],by_arm['backtracked_adam'][step]
        ca=next((c for c in a.get('candidates',[]) if c['alpha']==1),None)
        cb=next((c for c in b.get('candidates',[]) if c['alpha']==1),None)
        if ca is None or cb is None:continue
        def scores(rows):return {(r['pid'],r['seed'],r['split']):r['score'] for r in rows}
        equal_alpha=a['accepted_alpha']==b['accepted_alpha']
        checks.append(dict(step=step,score_before_exact=a['score_before']==b['score_before'],
            raw_gradient_norm_exact=a['raw_gradient_norm']==b['raw_gradient_norm'],
            proposed_displacement_norm_exact=a['proposed_adam_displacement_l2']==b['proposed_adam_displacement_l2'],
            full_proposal_training_scores_exact=scores(ca['train'])==scores(cb['train']),accepted_alpha_equal=equal_alpha,
            accepted_heldout_scores_exact=(scores(a['heldout'])==scores(b['heldout'])) if equal_alpha else None,
            note='Equality of logged norms and scores, not a stored full-tensor equality test.'))
        if not equal_alpha:break
    return checks

def dpo_stratification_summary(folder):
    training=load(folder/'records.json',[])
    base=load(folder/'base-generated-scores.json',[])
    base_lookup={(r['pid'],r['seed']):r['score'] for r in base}
    output={'complete':load(folder/'complete.json'),'provenance':load(folder/'provenance.json',{}),'arms':{},'training_records':training}
    bin_width=output['provenance'].get('bin_width',125)
    for arm in ['iid','stratified']:
        rs=[r for r in training if r['arm']==arm]
        evaluations=load(folder/f'{arm}-step64-noise-evaluation.json',[])
        generations=load(folder/f'{arm}-generated-scores.json',[])
        a={}
        if rs:
            a['training']={'updates':len(rs),'last':rs[-1],'median_seconds_per_update':statistics.median(r['seconds'] for r in rs),
                'total_update_seconds':sum(r['seconds'] for r in rs),
                'fraction_updates_all_8_bins_once':mean(r.get('bin_counts')==[1]*8 for r in rs),
                'mean_distinct_timestep_bins':mean(sum(x>0 for x in r.get('bin_counts',[])) for r in rs)}
        a['noise_evaluation']={};a['generation']={}
        for split,pids in [('train',range(4)),('development',range(4,8))]:
            selected=[r for r in evaluations if r['pid'] in pids]
            if selected:
                pairs=collections.defaultdict(list)
                for r in selected:pairs[r['pid'],r['pair']].append(r['logit'])
                pair_means=[mean(v) for v in pairs.values()]
                a['noise_evaluation'][split]={'pair_draws':len(selected),'prompts':len({r['pid'] for r in selected}),
                    'mean_loss':mean(r['loss'] for r in selected),'draw_accuracy':mean(float(r['logit']>0)+.5*float(r['logit']==0) for r in selected),
                    'mc_pair_accuracy':mean(float(v>0)+.5*float(v==0) for v in pair_means),
                    'per_prompt':[{ 'pid':pid,'mean_loss':mean(r['loss'] for r in selected if r['pid']==pid),
                        'mean_logit':mean(r['logit'] for r in selected if r['pid']==pid)} for pid in sorted({r['pid'] for r in selected})],
                    'per_timestep_bin':[{ 'bin':bin_id,'pair_draws':sum(r['timestep']//bin_width==bin_id for r in selected),
                        'mean_loss':mean(r['loss'] for r in selected if r['timestep']//bin_width==bin_id),
                        'mean_logit':mean(r['logit'] for r in selected if r['timestep']//bin_width==bin_id)} for bin_id in range(8)]}
            matched=[r for r in generations if r['pid'] in pids and (r['pid'],r['seed']) in base_lookup]
            if matched:
                deltas=[r['score']-base_lookup[r['pid'],r['seed']] for r in matched]
                pp={pid:mean(r['score']-base_lookup[r['pid'],r['seed']] for r in matched if r['pid']==pid) for pid in sorted({r['pid'] for r in matched})}
                a['generation'][split]={'images':len(matched),'prompts':len(pp),'mean_change':mean(deltas),'mean_absolute_change':mean(abs(v) for v in deltas),'win_fraction':mean(v>0 for v in deltas),'per_prompt_change':pp}
        output['arms'][arm]=a
    return output

def baseline_quality_summary(folder):
    records=load(folder/'records.json',[])
    baseline={(r['pid'],r['seed']):r['score'] for r in records if (r['resolution'],r['ddim_steps'])==(256,10)}
    panels=[]
    for resolution,steps in [(256,10),(256,30),(512,10),(512,30)]:
        selected=[r for r in records if (r['resolution'],r['ddim_steps'])==(resolution,steps) and (r['pid'],r['seed']) in baseline]
        if not selected:continue
        deltas=[r['score']-baseline[r['pid'],r['seed']] for r in selected]
        pp={pid:mean(r['score']-baseline[r['pid'],r['seed']] for r in selected if r['pid']==pid) for pid in sorted({r['pid'] for r in selected})}
        panels.append(dict(resolution=resolution,ddim_steps=steps,images=len(selected),prompts=len(pp),
            mean_score=mean(r['score'] for r in selected),mean_change=mean(deltas),median_change=statistics.median(deltas),
            win_fraction=mean(v>0 for v in deltas),per_prompt_change=pp,mean_seconds_per_image=mean(r['seconds'] for r in selected),
            complete_panel=len(selected)==16 and len(pp)==4))
    return dict(complete=load(folder/'complete.json'),failure=load(folder/'failure.json'),
        reproduction_check=load(folder/'reproduction-check.json'),provenance=load(folder/'provenance.json',{}),panels=panels)

def public_confirmation_summary(folder):
    """Describe the fixed-adapter, content-reviewed prompt panel without population inference."""
    records=load(folder/'records.json',[])
    provenance=load(folder/'provenance.json',{})
    completion=load(folder/'complete.json')
    source_summary=load(folder/'summary.json',{})
    errors=[];conditions=[];effects=[]
    expected={(str(r['prompt_id'])) for r in provenance.get('prompt_manifest',{}).get('prompts',[])}
    if records and not provenance:errors.append('Execution provenance is not yet available.')
    if provenance:
        manifest=provenance.get('prompt_manifest',{})
        if len(expected)!=32 or manifest.get('selection',{}).get('root_review_status')!='approved':
            errors.append('Execution provenance does not contain the approved 32-prompt manifest.')
    if completion:
        for check in ['frozen_base_unchanged','adapter_unchanged','source_adapter_unchanged','strict_deterministic_errors']:
            if completion.get(check) is not True:errors.append('Completion check not confirmed: '+check)
    keys=[(r['arm'],r['resolution'],r['ddim_steps'],str(r['prompt_id']),r['seed']) for r in records]
    if len(keys)!=len(set(keys)):errors.append('Duplicate condition/prompt/seed records.')
    for arm,resolution,steps in [('base',256,10),('iid',256,10),('base',512,10),('iid',512,10)]:
        selected=[r for r in records if (r['arm'],r['resolution'],r['ddim_steps'])==(arm,resolution,steps)]
        ids={str(r['prompt_id']) for r in selected}
        if not selected:continue
        conditions.append(dict(arm=arm,resolution=resolution,ddim_steps=steps,images=len(selected),prompts=len(ids),
            mean_score=mean(r['score'] for r in selected),median_score=statistics.median(r['score'] for r in selected),
            mean_seconds_per_image=mean(r['seconds'] for r in selected),total_seconds=sum(r['seconds'] for r in selected),
            complete_panel=len(selected)==32 and len(ids)==32 and (not expected or ids==expected)))
    contrasts=[('base_512_minus_256',('base',512,10),('base',256,10),False),
               ('dpo_256',('iid',256,10),('base',256,10),True),
               ('dpo_512',('iid',512,10),('base',512,10),True)]
    for name,adapted_config,base_config,same_noise in contrasts:
        base={(str(r['prompt_id']),r['seed']):r for r in records if (r['arm'],r['resolution'],r['ddim_steps'])==base_config}
        paired=[]
        for r in records:
            if (r['arm'],r['resolution'],r['ddim_steps'])!=adapted_config:continue
            b=base.get((str(r['prompt_id']),r['seed']))
            if b is None:continue
            noise_equal=r.get('initial_noise_sha256')==b.get('initial_noise_sha256') and bool(r.get('initial_noise_sha256'))
            if same_noise and not noise_equal:errors.append(f'{name}: unmatched noise for prompt {r["prompt_id"]}.')
            paired.append(dict(prompt_id=r['prompt_id'],seed=r['seed'],delta=r['score']-b['score'],base_score=b['score'],
                comparison_score=r['score'],same_noise=noise_equal))
        if not paired:continue
        ds=[r['delta'] for r in paired];ids={str(r['prompt_id']) for r in paired}
        # Two preidentified near-duplicate lyric prompts are not independent semantic clusters.
        nonsimilar=[r['delta'] for r in paired if int(r['prompt_id']) not in (1004,1005)]
        effects.append(dict(name=name,comparison_config=adapted_config,base_config=base_config,prompts=len(ids),images=len(paired),
            complete_panel=len(paired)==32 and len(ids)==32 and (not expected or ids==expected),
            mean_delta=mean(ds),median_delta=statistics.median(ds),mean_absolute_delta=mean(abs(d) for d in ds),
            win_count=sum(d>0 for d in ds),tie_count=sum(d==0 for d in ds),win_fraction=mean(d>0 for d in ds),
            min_delta=min(ds),max_delta=max(ds),requires_identical_noise=same_noise,
            noise_pairing_passed=all(r['same_noise'] for r in paired) if same_noise else None,
            without_two_similar_lyric_prompts=dict(prompts=len(nonsimilar),mean_delta=mean(nonsimilar)),paired_deltas=paired))
    # Independently recompute the GPU summary from its per-image records.
    summary_checks=[]
    for original in source_summary.get('conditions',[]):
        recomputed=next((r for r in conditions if (r['arm'],r['resolution'],r['ddim_steps'])==(original['arm'],original['resolution'],original['ddim_steps'])),None)
        if recomputed:summary_checks.append(abs(recomputed['mean_score']-original['mean_score'])<1e-10 and recomputed['images']==original['images'])
    for original in source_summary.get('dpo_effects',[]):
        recomputed=next((r for r in effects if r['name']==f'dpo_{original["resolution"]}'),None)
        if recomputed:summary_checks.append(abs(recomputed['mean_delta']-original['mean_delta'])<1e-10 and recomputed['prompts']==original['prompts'])
    if summary_checks and not all(summary_checks):errors.append('GPU aggregate summary disagrees with recomputed per-image records.')
    return dict(records=len(records),complete=completion,failure=load(folder/'failure.json'),provenance=provenance,
        source_summary=source_summary,conditions=conditions,effects=effects,validation_errors=errors,
        source_summary_checks=len(summary_checks),source_summary_checks_passed=all(summary_checks) if summary_checks else None,
        complete_run=bool(completion and completion.get('images')==128 and len(records)==128 and len(conditions)==4
            and all(r['complete_panel'] for r in conditions) and len(effects)==3 and all(r['complete_panel'] for r in effects) and not errors),
        interpretation='Descriptive fixed-adapter comparisons on 32 filtered development prompts, one generation seed per prompt; no algorithm-level or unfiltered-population confidence claim.')

def main():
    precision=load(RESULTS/'precision-control/records.json',[])
    stages=load(RESULTS/'root-cause/stages.json',[])
    gradients=load(RESULTS/'root-cause/gradients.json',[])
    updates=load(RESULTS/'root-cause/updates.json',[])
    forward=load(RESULTS/'root-cause/forward-modes.json',[])
    cfg=load(RESULTS/'cfg-transfer/records.json',[])
    cfg_checks=load(RESULTS/'cfg-transfer/reproduction-checks.json',{})
    original_adam_raw=load(RESULTS/'adam-trust-control/records.json',[])
    original_adam_baseline=load(RESULTS/'adam-trust-control/baseline.json',{})
    original_adam=summarize_adam(original_adam_raw,original_adam_baseline)
    # The original CUDA-resize comparison is confounded. Do not silently
    # present its arm difference as an intervention effect while rerun is pending.
    adam_source='adam-trust-deterministic'
    adam_raw=load(RESULTS/adam_source/'records.json',[])
    adam_baseline=load(RESULTS/adam_source/'baseline.json',{})
    adam_provenance=load(RESULTS/adam_source/'provenance.json',{})
    resize=load(RESULTS/'deterministic-resize/records.json',[])
    resize_errors=load(RESULTS/'deterministic-resize/errors.json',[])
    resize_summary=[]
    for mode in ['cuda_resize','cpu_resize']:
        rs=[r for r in resize if r['mode']==mode]
        if rs:
            resize_summary.append(dict(mode=mode,repeats=len(rs),
                all_gradients_exact=all(r['gradient_repeat']['exact'] for r in rs),
                all_deltas_exact=all(r['delta_repeat']['exact'] for r in rs),
                max_gradient_relative_repeat_error=max(r['gradient_repeat']['relative_l2_error'] for r in rs),
                max_delta_relative_repeat_error=max(r['delta_repeat']['relative_l2_error'] for r in rs),
                candidate_score_span=max(r['candidate_score'] for r in rs)-min(r['candidate_score'] for r in rs),
                baseline_score_span=max(r['baseline_score'] for r in rs)-min(r['baseline_score'] for r in rs),
                strict_error_mode=all(r['deterministic_error_mode'] for r in rs),
                cpu_vs_cuda_pixel_max_abs=max([r.get('pixels_vs_cuda_max_abs',0) for r in rs]),
                mean_seconds=mean(r['seconds'] for r in rs)))
    original_first={}
    for arm in ['plain_adam','backtracked_adam']:
        r=next((r for r in original_adam_raw if r['arm']==arm and r['step']==1),None)
        if r:
            c=next((c for c in r.get('candidates',[]) if c['alpha']==1.),None)
            if c:original_first[arm]=dict(score_before=r['score_before'],first_full_proposal_score=c['training_score'],first_full_proposal_gain=c['actual_gain'],raw_gradient_norm=r['raw_gradient_norm'],proposed_delta_l2=r['proposed_adam_displacement_l2'])
    ledger=load(HERE/'budget-ledger.json',{})
    complete={name:load(RESULTS/name/'complete.json') for name in ['root-cause','precision-control','cfg-transfer','deterministic-resize','adam-trust-control','adam-trust-deterministic','dpo-stratification','baseline-quality','public-confirmation']}
    cfg_contrasts=paired_cfg(cfg);adam=summarize_adam(adam_raw,adam_baseline)
    adam_final_panels=final_adam_panels(adam_raw,adam_baseline,complete.get('adam-trust-deterministic'))
    adam_initial_checks=initial_proposal_checks(adam_raw)
    dpo=dpo_stratification_summary(RESULTS/'dpo-stratification')
    quality=baseline_quality_summary(RESULTS/'baseline-quality')
    public=public_confirmation_summary(RESULTS/'public-confirmation')
    precision_summary=[]
    for r in precision:
        values=r.get('records',[])
        if values:
            best=min(values,key=lambda x:x['relative_error'])
            precision_summary.append(dict(precision=r['precision'],case=r['case'],gradient_norm=r['gradient_norm'],cosine_to_fp32_gradient=r.get('cosine_to_fp32_gradient'),best_relative_error=best['relative_error'],best_epsilon=best['epsilon'],points=len(values)))
    full64=next((r for r in precision_summary if r['precision']=='fp64' and r['case']=='full10'),None)
    full32=next((r for r in precision_summary if r['precision']=='fp32' and r['case']=='full10'),None)
    stage_groups=collections.defaultdict(list)
    for r in stages:stage_groups[(r['stage'],r.get('step'),r.get('direction'))].append(r)
    stage_summary=[]
    for key,rs in stage_groups.items():
        best=min(rs,key=lambda r:r['relative_error']);stage_summary.append(dict(stage=key[0],step=key[1],direction=key[2],best_relative_error=best['relative_error'],epsilon=best['epsilon'],probes=len(rs)))
    summary=dict(generated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completion=complete,precision=precision_summary,
        local_stages=stage_summary,forward_max_score_span=max([r['score_span'] for r in forward],default=None),cfg_contrasts=cfg_contrasts,cfg_reproduction=cfg_checks,
        public_confirmation=public,baseline_quality=quality,dpo_stratification=dpo,adam=adam,adam_final_panels=adam_final_panels,adam_initial_proposal_checks=adam_initial_checks,adam_source=adam_source,original_adam_confounded=original_adam,original_adam_first_full_proposal=original_first,deterministic_resize=resize_summary,deterministic_resize_errors=resize_errors,budget=ledger,read_warnings=WARNINGS,
        limits=['FP64 test isolates UNet + DDIM with a fixed latent scalar objective; it is not end-to-end FP64 PickScore training.',
                'Full gradient magnitude remains large in FP64; precision is a validation tool, not a demonstrated stabilization fix.',
                'Lower guidance changes generated images and conditioning; local sensitivity reduction alone is not a quality claim.',
                'CFG development panel is four prompts and four seeds, with one trained adapter per arm.',
                'Original CUDA-resize Adam arms had different first full proposals from the same initialization; their arm difference is confounded and is not causal evidence.',
                'CPU bicubic-AA resize tests backward repeatability; it does not cure FP32 forward rounding or full-trajectory conditioning.',
                'Full-sampler amplification is reproduced with plain PickScore and no H, H_c, or transport cost; geometry may add amplification but cannot be the only cause.',
                'Diffusion DPO does not backpropagate through the full sampler or PickScore resize; pathwise fixes do not automatically explain its transfer limits.',
                'Training-time loss variation is confounded by changing parameters; the DPO comparison is not a fixed-weight estimator-variance measurement.',
                'The baseline-quality resolution comparison reuses seed identifiers but changes latent dimensions and trajectories; it is not the same image rendered at a larger size.',
                'CPU-resize/Adam GPU tests used a patch before the serialized preprocessing protocol identifier was updated; the candidate patch uses preprocessing protocol v6 and numerical-policy v1. Raw provenance is retained, not rewritten.',
                'Public confirmation uses 32 content-filtered prompts from our fine-tuning heldout pool, originally from Pick-a-Pic train; not the official dataset test set or a representative unfiltered sample.',
                'Public confirmation has one image per prompt and one fixed IID adapter trained on only four handwritten prompts; it does not audit the original 1000-prompt production adapter.',
                'Two public confirmation prompts contain closely similar lyric text; prompt records are not necessarily independent semantic examples.',
                'Backtracking enforces training improvement by selection; held-out gains and added computation must be reported separately.',
                'Adam control has two training prompts, two new prompts, four training images and eight held-out images; no population-quality claim.'])
    (HERE/'report-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.labelsize':9})
    fig,axes=plt.subplots(2,3,figsize=(16,9.5),constrained_layout=True)
    ax=axes[0,0]
    for r in precision:
        values=r.get('records',[])
        if not values:continue
        values=sorted(values,key=lambda v:v['epsilon'])
        ax.plot([v['epsilon'] for v in values],[max(v['relative_error'],1e-16) for v in values],
                marker='o',linestyle='-' if r['case']=='full10' else '--',color='#007c91' if r['precision']=='fp64' else '#d05b35',label=f"{r['precision'].upper()} / {r['case']}")
    ax.set(title='A · Precision separates rounding from autograd',xlabel='Parameter perturbation L2',ylabel='Finite-difference relative error',xscale='log',yscale='log')
    if precision:ax.legend(fontsize=7);ax.grid(alpha=.2)
    else:pending(ax,'Precision control pending')

    ax=axes[0,1]
    for seed in sorted({r['seed'] for r in gradients}):
        rs=sorted([r for r in gradients if r['seed']==seed and r['horizon']==10],key=lambda r:r['guidance'])
        if rs:ax.plot([r['guidance'] for r in rs],[r['gradient_norm'] for r in rs],'-o',label=f'Seed {seed}')
    ax.set(title='B · Lower guidance reduces local sensitivity',xlabel='Classifier-free guidance',ylabel='Full reward gradient L2 norm',yscale='log')
    if gradients:ax.legend(fontsize=8);ax.grid(alpha=.2)
    else:pending(ax,'Guidance derivative checks pending')

    ax=axes[0,2]
    for guidance in sorted({r['guidance'] for r in updates}):
        for seed in sorted({r['seed'] for r in updates}):
            rs=sorted([r for r in updates if r['guidance']==guidance and r['seed']==seed and r['direction_horizon']==10],key=lambda r:r['epsilon'])
            if rs:ax.plot([r['epsilon'] for r in rs],[r['reward_gain'] for r in rs],marker='o',linestyle='-' if seed==329 else '--',label=f'g={guidance}, seed {seed}')
    ax.axhline(0,color='gray',lw=.7);ax.set(title='C · A local gradient is not a large-step guarantee',xlabel='Normalized gradient-ascent displacement L2',ylabel='Actual in-sample PickScore change',xscale='log')
    if updates:ax.legend(fontsize=7);ax.grid(alpha=.2)
    else:pending(ax,'Parameter displacement checks pending')

    ax=axes[1,0]
    usable=[r for r in cfg_contrasts if r['complete_panel']]
    if usable:
        labels=[]
        for i,r in enumerate(usable):
            label=('fresh' if r['arm']=='fresh' else 'high LR')+f"\ng={r['guidance']:g}"+('\nscaled' if r['mode']=='conditional_only_scaled' else '\ncond-only')
            labels.append(label);vals=list(r['per_prompt_delta'].values())
            ax.scatter([i+(j-1.5)*.07 for j in range(len(vals))],vals,color='#73959d',alpha=.8,s=24)
            ax.scatter([i],[r['mean_delta']],color='#b34624',marker='D',s=35)
        ax.set_xticks(range(len(labels)),labels,fontsize=7);ax.axhline(0,color='gray',lw=.7);ax.grid(axis='y',alpha=.2)
        ax.text(.02,.98,'dots: prompts; diamond: mean',transform=ax.transAxes,va='top',fontsize=7)
    else:pending(ax,'Waiting for complete paired CFG panels\n(16 images per intervention)')
    ax.set(title='D · CFG transfer: paired intervention minus standard',ylabel='PickScore change')

    ax=axes[1,1]
    for arm,color in [('plain_adam','#d05b35'),('backtracked_adam','#007c91')]:
        rs=sorted([r for r in adam if r['arm']==arm],key=lambda r:r['step'])
        if rs:
            ax.plot([0]+[r['step'] for r in rs],[0]+[r['train_gain_from_baseline'] for r in rs],'-o',color=color,label=arm.replace('_',' ')+' / train')
            new=[r for r in rs if 'new_prompt_new_seed' in r['heldout_gain']]
            if new:ax.plot([0]+[r['step'] for r in new],[0]+[r['heldout_gain']['new_prompt_new_seed'] for r in new],'--s',color=color,label=arm.replace('_',' ')+' / new prompts')
    ax.axhline(0,color='gray',lw=.7);ax.set(title='E · Corrected Adam: train selection vs held-out behavior',xlabel='Optimizer-state update',ylabel='PickScore change from baseline')
    if adam:ax.legend(fontsize=7);ax.grid(alpha=.2)
    else:pending(ax,'Deterministic-resize Adam rerun pending\nOriginal CUDA-resize arm comparison is confounded')

    ax=axes[1,2]
    arm_stats=[]
    for arm in ['plain_adam','backtracked_adam']:
        rs=[r for r in adam if r['arm']==arm]
        if rs:arm_stats.append((arm,mean(r['candidate_training_images'] for r in rs),mean(r['seconds'] for r in rs),len(rs)))
    if arm_stats:
        ax.bar(range(len(arm_stats)),[x[1] for x in arm_stats],color=['#d05b35','#007c91'][:len(arm_stats)])
        ax.set_xticks(range(len(arm_stats)),[x[0].replace('_','\n') for x in arm_stats])
        for i,(_,n,sec,steps) in enumerate(arm_stats):ax.text(i,n+.2,f'{sec:.1f}s/update\n{steps} updates',ha='center',fontsize=8)
        ax.set_ylim(0,max(x[1] for x in arm_stats)*1.35+1);ax.grid(axis='y',alpha=.2)
    else:pending(ax,'Corrected backtracking overhead pending')
    ax.set(title='F · Validation consumes extra generation work',ylabel='Candidate training images evaluated per update')
    fig.suptitle('SD1.5 LoRA root-cause controls · L4 · exploratory small panels, not a quality benchmark',fontsize=13)
    figure=HERE/'root-cause-diagnostics.png';fig.savefig(figure,dpi=170);plt.close(fig)

    dpo_figure=None
    if dpo['training_records']:
        dfig,daxes=plt.subplots(1,3,figsize=(14,4.3),constrained_layout=True)
        ax=daxes[0]
        for arm,color in [('iid','#d05b35'),('stratified','#007c91')]:
            rs=sorted([r for r in dpo['training_records'] if r['arm']==arm],key=lambda r:r['step'])
            if rs:
                losses=[r['loss'] for r in rs];steps=[r['step'] for r in rs]
                ax.plot(steps,losses,color=color,alpha=.25,lw=.8)
                ax.plot(steps,[mean(losses[max(0,i-7):i+1]) for i in range(len(losses))],color=color,label=arm+' (8-update mean)')
        ax.set(title='DPO fit with equal update counts',xlabel='Update',ylabel='Training loss');ax.legend(fontsize=7);ax.grid(alpha=.2)
        ax=daxes[1];pos=[];labels=[];values=[]
        for arm,a in dpo['arms'].items():
            for split,r in a['noise_evaluation'].items():pos.append(len(pos));labels.append(arm+'\n'+split);values.append(r['mean_loss'])
        if values:
            ax.bar(pos,values,color=['#73959d' if 'train' in label else '#d7a48b' for label in labels]);ax.set_xticks(pos,labels,fontsize=7);ax.axhline(math.log(2),color='gray',ls='--',lw=.8,label='zero-adapter baseline');ax.legend(fontsize=7)
        else:pending(ax,'Held-out corruption evaluation pending')
        ax.set(title='Matched held-out corruption loss',ylabel='Mean DPO loss');ax.grid(axis='y',alpha=.2)
        ax=daxes[2];labels=[]
        for arm,a in dpo['arms'].items():
            for split,r in a['generation'].items():
                if r['images']!=16:continue
                i=len(labels);labels.append(arm+'\n'+split);vals=list(r['per_prompt_change'].values())
                ax.scatter([i+(j-1.5)*.06 for j in range(len(vals))],vals,color='#73959d',s=22);ax.scatter([i],[r['mean_change']],marker='D',color='#b34624',s=35)
        if labels:ax.set_xticks(range(len(labels)),labels,fontsize=7);ax.axhline(0,color='gray',lw=.7);ax.grid(axis='y',alpha=.2)
        else:pending(ax,'Paired generation evaluation pending')
        ax.set(title='Generation transfer is a separate endpoint',ylabel='PickScore change vs matched base')
        dfig.suptitle('DPO: IID vs timestep strata · four training and four dev prompts · descriptive single-run control',fontsize=11)
        dpo_figure=HERE/'dpo-stratification-diagnostics.png';dfig.savefig(dpo_figure,dpi=170);plt.close(dfig)

    quality_figure=None
    quality_panels=[r for r in quality['panels'] if r['complete_panel']]
    if quality_panels:
        qfig,qaxes=plt.subplots(1,2,figsize=(10,4.1),constrained_layout=True)
        labels=[str(r['resolution'])+' px / '+str(r['ddim_steps'])+' steps' for r in quality_panels]
        for i,r in enumerate(quality_panels):
            vals=list(r['per_prompt_change'].values())
            qaxes[0].scatter([i+(j-1.5)*.06 for j in range(len(vals))],vals,color='#73959d',s=23)
            qaxes[0].scatter([i],[r['mean_change']],color='#b34624',marker='D',s=36)
        qaxes[0].set_xticks(range(len(labels)),labels,fontsize=8,rotation=15)
        qaxes[0].axhline(0,color='gray',lw=.7);qaxes[0].grid(axis='y',alpha=.2)
        qaxes[0].set(title='Frozen base: configuration effect',ylabel='PickScore change vs 256 px / 10 steps')
        qaxes[1].bar(range(len(labels)),[r['mean_seconds_per_image'] for r in quality_panels],color='#73959d')
        qaxes[1].set_xticks(range(len(labels)),labels,fontsize=8,rotation=15)
        qaxes[1].set(title='Measured generation + scoring time',ylabel='Seconds per image');qaxes[1].grid(axis='y',alpha=.2)
        qfig.suptitle('Four development prompts × four seeds · changing resolution changes the noise tensor',fontsize=11)
        quality_figure=HERE/'baseline-quality-diagnostics.png';qfig.savefig(quality_figure,dpi=170);plt.close(qfig)

    public_figure=None
    public_effects={r['name']:r for r in public['effects'] if r['complete_panel']}
    if public_effects:
        pfig,paxes=plt.subplots(1,3,figsize=(14,4.6),constrained_layout=True)
        ax=paxes[0];effect=public_effects.get('base_512_minus_256')
        if effect:
            values=[r['delta'] for r in effect['paired_deltas']]
            ax.scatter([(i%8-3.5)*.04 for i in range(len(values))],values,color='#73959d',alpha=.8,s=23)
            ax.scatter([.45],[effect['mean_delta']],marker='D',color='#b34624',s=46,label='Mean')
            ax.scatter([.62],[effect['median_delta']],marker='_',color='#17313e',s=130,label='Median')
            ax.set_xticks([0],['512 minus 256 px\n10 DDIM steps / guidance 7.5']);ax.legend(fontsize=7)
            ax.set_xlim(-.35,.85);ax.axhline(0,color='gray',lw=.8);ax.grid(axis='y',alpha=.2)
        else:pending(ax,'Complete base-resolution contrast pending')
        ax.set(title='A · Base pipeline: 32 prompt differences',ylabel='PickScore change')
        ax=paxes[1]
        for i,(name,label) in enumerate([('dpo_256','256 px / 10 steps'),('dpo_512','512 px / 10 steps')]):
            effect=public_effects.get(name)
            if not effect:continue
            vals=[r['delta'] for r in effect['paired_deltas']]
            ax.scatter([i+(j%8-3.5)*.025 for j in range(len(vals))],vals,color='#73959d',alpha=.75,s=22)
            ax.scatter([i+.18],[effect['mean_delta']],marker='D',color='#b34624',s=42)
        ax.set_xticks([0,1],['256 px / 10 steps','512 px / 10 steps'],fontsize=8)
        ax.axhline(0,color='gray',lw=.8);ax.grid(axis='y',alpha=.2)
        ax.set(title='B · Same IID adapter: matched-noise effects',ylabel='DPO minus base PickScore')
        ax=paxes[2];pcs=[r for r in public['conditions'] if r['complete_panel']]
        labels=[r['arm']+'\n'+str(r['resolution'])+' px' for r in pcs]
        ax.bar(range(len(pcs)),[r['mean_seconds_per_image'] for r in pcs],color=['#73959d' if r['arm']=='base' else '#d7a48b' for r in pcs])
        ax.set_xticks(range(len(labels)),labels,fontsize=8);ax.grid(axis='y',alpha=.2)
        ax.set(title='C · Measured inference cost',ylabel='Seconds / image, scoring and saving included')
        pfig.suptitle('32 filtered public development prompts · one seed each · one fixed four-prompt-trained adapter',fontsize=11)
        public_figure=HERE/'public-confirmation-diagnostics.png';pfig.savefig(public_figure,dpi=170);plt.close(pfig)

    body='<h1>Preference-learning GPU diagnostics</h1><p class="meta">'+escape(summary['generated_at_utc'])+' · rebuilt from locally collected artifacts</p>'
    body+='<div class="callout"><b>Scope:</b> Fresh SD1.5 rank-8 LoRA controls and adapters from the previous small pilot. These experiments do not audit unavailable production weights or reproduce the original SDXL teacher bank.</div>'
    q512=next((r for r in quality['panels'] if r['resolution']==512 and r['ddim_steps']==10 and r['complete_panel']),None)
    if q512:
        body+=f'<div class="callout"><b>The starting sampler is a major quality limitation in the first panel.</b> With no training, moving from 256 to 512 pixels at the same 10 DDIM steps raises mean PickScore by {fmt(q512["mean_change"],6)} across 16 images from four handwritten development prompts ({round(q512["win_fraction"]*16)}/16 wins). A stronger base sampler is a separate result from better preference learning. The original public-prompt confirmation below tests the resolution effect and this fixed DPO adapter independently.</div>'
    if public['complete_run']:
        pb=public_effects['base_512_minus_256'];p256=public_effects['dpo_256'];p512=public_effects['dpo_512']
        body+=f'<div class="callout"><b>Public-prompt confirmation:</b> changing the base sampler from 256 to 512 pixels at the same 10 DDIM steps changes mean PickScore by {fmt(pb["mean_delta"],6)} ({pb["win_count"]}/32 prompt wins). The fixed IID-DPO adapter changes mean score by {fmt(p256["mean_delta"],6)} at 256 pixels and {fmt(p512["mean_delta"],6)} at 512 pixels. These are descriptive results on a filtered development subset, not an estimate of algorithm-level improvement.</div>'
    body+='<h2>What the tests establish</h2>'
    if full64 and full32:
        body+=f'<p><b>The latent-only full denoising derivative agrees in FP64.</b> Its best finite-difference relative error is {fmt(full64["best_relative_error"])} at perturbation {fmt(full64["best_epsilon"])}. The FP64-to-FP32 full-gradient cosine is {fmt(full64["cosine_to_fp32_gradient"],6)}, and gradient norms are {fmt(full64["gradient_norm"])} versus {fmt(full32["gradient_norm"])}. The large sensitivity therefore remains in higher precision. The result supports amplified forward-rounding and nonlinear sensitivity as explanations for poor tiny-perturbation FP32 checks; it does not identify a broken autograd formula.</p>'
        body+='<p><b>Precision is diagnostic here, not a demonstrated training fix.</b> This control promotes the same FP32-stored UNet weights exactly to FP64 and differentiates a fixed latent scalar objective through UNet + DDIM. It does not validate end-to-end PickScore in FP64. The earlier whole-reward FP32 finite-difference mismatch should not be presented as proof that the full mathematical gradient is wrong.</p>'
    else:body+='<p class="pending">Precision findings remain partial; inspect the completion table before drawing a conclusion.</p>'
    if forward:body+=f'<p>The tested graph-free, production no-grad, and production grad forwards agree in score to a maximum span of {fmt(summary["forward_max_score_span"])} across {len(forward)} tested states. Local denoiser and terminal-decoder checks are reported below; these do not prove every possible checkpoint or numerical path is correct.</p>'
    body+='<p>Lower guidance reduces gradient norms in the tested seeds. It also changes the images and conditioning strength, so this is a local stability result, not a generation-quality claim. Large parameter displacements can leave the local linear regime even when the local derivative is correct.</p>'
    body+='<p><b>H and H<sub>c</sub> are not required to reproduce the amplification.</b> These full-sampler controls differentiate plain PickScore, without optimal transport or either geometry matrix. Geometry scaling could amplify a training signal further, but changing geometry alone cannot remove the sampler sensitivity already present here.</p>'
    body+='<img class="figure" alt="Precision, gradient sensitivity, CFG transfer, and Adam trust-region controls" src="data:image/png;base64,'+base64.b64encode(figure.read_bytes()).decode()+'">'
    body+='<p><b>These pathwise-gradient findings do not directly diagnose DPO.</b> Diffusion DPO differentiates a single conditional denoising prediction, not the full image sampler or the PickScore resize used for labeling/evaluation. Its preference-transfer behavior is examined separately below.</p>'
    body+='<h2>Execution and budget</h2>'
    body+='<div class="callout"><b>Protocol bookkeeping:</b> the corrected CPU-resize/Adam GPU tests exercised a code patch before its serialized preprocessing protocol identifier was updated. Their raw provenance retains the historical identifier and has not been rewritten. The candidate patch uses preprocessing protocol version 6; numerical-policy version remains 1. Reproducible follow-ups must record the corrected preprocessing protocol and code hash.</div>'
    body+=table(['Experiment','Completion'],[[name,'pending' if value is None else json.dumps(value,ensure_ascii=False)] for name,value in complete.items()])
    body+='<p>Budget and resource status are copied from the ledger. Estimated compute costs are not reconciled billing and may exclude transfers or tax.</p><pre>'+escape(json.dumps(ledger,indent=2))+'</pre>'
    body+='<h2>Precision and local derivative evidence</h2>'+table(['Arithmetic','Scope','Gradient norm','Cosine to FP32','Best FD error','Perturbation'],[[r['precision'],r['case'],fmt(r['gradient_norm']),fmt(r['cosine_to_fp32_gradient'],6),fmt(r['best_relative_error']),fmt(r['best_epsilon'])] for r in precision_summary])
    body+='<p>The following are the best agreement points from each perturbation sweep, not uniform error bounds. Different step projections use different scalar objectives.</p>'+table(['Stage','Step','Direction','Best relative error','Perturbation','Probes'],[[r['stage'],r['step'],r['direction'],fmt(r['best_relative_error']),fmt(r['epsilon']),r['probes']] for r in stage_summary])
    body+='<h2>CFG transfer intervention</h2><p>DPO trains conditional denoising, while a shared LoRA also changes unconditional predictions during guided generation. Standard CFG changes the guided prediction by g·Δconditional + (1−g)·Δunconditional. The conditional-only intervention uses the base unconditional branch, giving g·Δconditional. A scaled control instead gives Δconditional. That scaled control removes multiplication by guidance; it is <b>not exact vector-norm matching</b> to the standard combined update. Both model calls retain batch size two.</p>'
    body+='<p>Historical baseline and standard-CFG scores must reproduce the previous run within the recorded tolerance before interpreting interventions. Each full comparison uses the same four development prompts and four generation seeds per prompt. A single adapter per arm and four prompts cannot establish a reliable quality improvement.</p>'
    body+=table(['Historical configuration','Images checked','Maximum score difference','Tolerance','Passed'],[[arm,r.get('images'),fmt(r.get('max_abs_score_difference')),fmt(r.get('tolerance')),fmt(r.get('passed'))] for arm,r in cfg_checks.items()])
    body+=table(['Adapter','Guidance','Intervention','Matched images','Mean Δ vs standard','Image win fraction','Per-prompt mean Δ','Complete panel'],[[r['arm'],r['guidance'],r['mode'],r['images'],fmt(r['mean_delta']),fmt(r['win_fraction']),', '.join(f'{k}: {fmt(v)}' for k,v in r['per_prompt_delta'].items()),fmt(r['complete_panel'])] for r in cfg_contrasts])
    if any(not r['complete_panel'] for r in cfg_contrasts):body+='<p class="pending">Some CFG contrasts are partial. They are listed for progress tracking and excluded from the figure until all 16 paired images are present.</p>'
    body+='<h2>Backward repeatability and deterministic resize</h2><div class="callout"><b>The original Adam-arm comparison is confounded.</b> Despite matching initialization, its first full-step proposals produced different outputs. PyTorch also warned that CUDA bicubic antialiased-resize backward lacks a deterministic implementation. The original arm difference must not be attributed cleanly to backtracking. The main plots and tables below use only the corrected deterministic-resize rerun when available.</div>'
    body+=table(['Original arm','Initial score','First full-proposal score','First full-proposal gain','Raw gradient norm','Proposed displacement L2'],[[arm,fmt(r['score_before'],8),fmt(r['first_full_proposal_score'],8),fmt(r['first_full_proposal_gain'],8),fmt(r['raw_gradient_norm'],8),fmt(r['proposed_delta_l2'],8)] for arm,r in original_first.items()])
    body+='<p>The intervention computes the same FP32 bicubic antialiased resize on CPU, with autograd retained through GPU→CPU→GPU copies. Crop, normalization, interpolation settings, and reward model remain unchanged. CPU interpolation can differ slightly from CUDA in forward rounding. The CPU mode enables deterministic errors, rather than allowing warnings.</p>'
    body+=table(['Resize backend','Repeats','Exact repeated gradients','Exact repeated Adam steps','Max gradient relative repeat error','Max step relative repeat error','Candidate score span','Strict errors enabled','CPU/CUDA pixel max difference','Seconds/repeat'],[[r['mode'],r['repeats'],fmt(r['all_gradients_exact']),fmt(r['all_deltas_exact']),fmt(r['max_gradient_relative_repeat_error']),fmt(r['max_delta_relative_repeat_error']),fmt(r['candidate_score_span']),fmt(r['strict_error_mode']),fmt(r['cpu_vs_cuda_pixel_max_abs']),fmt(r['mean_seconds'])] for r in resize_summary])
    cpu_result=next((r for r in resize_summary if r['mode']=='cpu_resize'),None)
    if cpu_result and cpu_result['repeats']>=3 and cpu_result['all_gradients_exact'] and cpu_result['all_deltas_exact'] and cpu_result['candidate_score_span']==0 and cpu_result['strict_error_mode'] and not resize_errors:
        body+='<p><b>Repeatability control passed in the tested case:</b> three CPU-resize runs produced identical gradients, Adam displacements, and candidate scores with deterministic errors enabled. This validates a repeatability repair for that prompt/seed and execution path. It does not repair the separate FP32 forward-conditioning problem or establish held-out quality.</p>'
    elif cpu_result:
        body+='<p class="pending">CPU-resize results are partial or do not yet satisfy all repeatability checks. Inspect repeats, exactness, errors, and completion before calling this a working fix.</p>'
    else:body+='<p class="pending">Deterministic-resize repeatability results are pending.</p>'
    if resize_errors:body+='<pre>'+escape(json.dumps(resize_errors,indent=2))+'</pre>'
    body+='<h2>Corrected Adam displacement and backtracking</h2><p>The following uses the <code>adam-trust-deterministic</code> rerun; the original confounded results are excluded. Both arms start from the same adapter and propose AdamW updates at learning rate 10⁻⁵ with gradient clipping at one. Backtracking tests fractions of the proposed displacement using four fixed training images only. Optimizer moments advance even if the displacement is shortened or rejected. Held-out evaluations are never used for acceptance.</p><p><b>Training improvement is selected by construction.</b> A monotone training curve is therefore not independent evidence of generalization. Assess new seeds and new prompts separately, and account for extra candidate generations. The control has two training prompts, two new prompts, four training images and eight held-out images; it cannot establish population-level quality.</p>'
    body+='<p><b>Endpoint comparison:</b> each panel contains four images from only two prompts (two seeds each). Training images determine acceptance; seen-prompt/new-seed and new-prompt/new-seed panels do not. Report endpoint changes against each panel’s own matched baseline. Partial endpoints are labeled explicitly, and no confidence interval or population-benefit claim is inferred from these counts.</p>'
    body+=table(['Arm','Update/status','Panel','Images / prompts','Baseline mean','Endpoint mean','Mean change','Median change','Image win fraction','Per-prompt change'],[[r['arm'],str(r['step'])+(' / final' if r['final'] else ' / partial'),r['panel'],str(r['images'])+' / '+str(r['prompts']),fmt(r['baseline_mean'],6),fmt(r['endpoint_mean'],6),fmt(r['mean_change'],6),fmt(r['median_change'],6),fmt(r['win_fraction']),', '.join(f'{pid}: {fmt(v,6)}' for pid,v in r['per_prompt_change'].items())] for r in adam_final_panels])
    final_lookup={(r['arm'],r['panel']):r for r in adam_final_panels if r['final']}
    if all((arm,split) in final_lookup for arm in ['plain_adam','backtracked_adam'] for split in ['train','seen_prompt_new_seed','new_prompt_new_seed']):
        pt=final_lookup['plain_adam','train']['mean_change'];bt=final_lookup['backtracked_adam','train']['mean_change']
        ps=final_lookup['plain_adam','seen_prompt_new_seed']['mean_change'];bs=final_lookup['backtracked_adam','seen_prompt_new_seed']['mean_change']
        pn=final_lookup['plain_adam','new_prompt_new_seed']['mean_change'];bn=final_lookup['backtracked_adam','new_prompt_new_seed']['mean_change']
        body+=f'<p><b>Observed final endpoints:</b> plain/backtracked training gains are {fmt(pt,6)} / {fmt(bt,6)}; new-seed gains on seen prompts are {fmt(ps,6)} / {fmt(bs,6)}; new-prompt gains are {fmt(pn,6)} / {fmt(bn,6)}.</p>'
        if bn<=0:
            body+='<p><b>Backtracking is not demonstrated to solve new-prompt quality here.</b> Its new-prompt mean remains below the matched baseline. The selected training gain and any seen-prompt transfer are separate findings; this tiny panel cannot establish population benefit or harm.</p>'
        else:body+='<p>The positive observed new-prompt mean is exploratory evidence on only two new prompts. It is not a demonstrated population-quality benefit, and the selected training improvement must not be treated as independent validation.</p>'
    if adam_initial_checks:
        body+='<p>Corrected-run consistency checks below compare logged quantities while the arms still share an update history. Once accepted fractions differ, subsequent states should differ. Matching norms and output scores are useful checks; they are not a substitute for stored full-tensor equality.</p>'
        body+=table(['Update','Initial score exact','Raw gradient norm exact','Proposed step norm exact','Full-proposal train scores exact','Accepted fractions equal','Accepted held-out scores exact'],[[r['step'],fmt(r['score_before_exact']),fmt(r['raw_gradient_norm_exact']),fmt(r['proposed_displacement_norm_exact']),fmt(r['full_proposal_training_scores_exact']),fmt(r['accepted_alpha_equal']),'not expected after different acceptance' if r['accepted_heldout_scores_exact'] is None else fmt(r['accepted_heldout_scores_exact'])] for r in adam_initial_checks])
    if adam_provenance:body+='<p>Candidate fractions: '+escape(adam_provenance.get('alphas'))+'; minimum training gain: '+escape(adam_provenance.get('minimum_training_gain'))+'.</p>'
    body+=table(['Arm','Update','Accepted fraction','Train Δ from initial','Seen prompt/new seed Δ','New prompt/new seed Δ','Proposed / accepted L2','Candidate images','Seconds'],[[r['arm'],r['step'],fmt(r['accepted_alpha']),fmt(r['train_gain_from_baseline']),fmt(r['heldout_gain'].get('seen_prompt_new_seed')),fmt(r['heldout_gain'].get('new_prompt_new_seed')),fmt(r['proposed_displacement'])+' / '+fmt(r['accepted_displacement']),r['candidate_training_images'],fmt(r['seconds'])] for r in adam])
    body+='<p>Candidate-image counts measure acceptance evaluation only. They exclude gradient forward/recompute work, common baseline evaluations, and the eight held-out images evaluated after each update. Wall-clock seconds include the recorded update and its evaluations.</p>'
    adam_examples=HERE/'adam-heldout-examples.png'
    if adam_examples.exists():
        body+='<h3>Fixed-seed visual audit</h3><p>These examples show the corrected Adam baseline and endpoint images. They are illustrative, selected from the already small held-out panel; they are not human-preference labels or a substitute for the complete per-image score table.</p><a href="adam-heldout-examples.png"><img class="figure" alt="Matched held-out baseline and corrected Adam endpoint images" src="data:image/png;base64,'+base64.b64encode(adam_examples.read_bytes()).decode()+'"></a>'
    body+='<h2>DPO: timestep stratification</h2><p>This separate experiment compares IID timestep sampling with one draw from each of eight strata per update, with uniform marginal timestep coverage. Both arms use the same small preference bank, fresh corruptions, equal update counts, and matched evaluation seeds. Unlike the pathwise reward objective above, DPO does not differentiate the full sampler or PickScore preprocessing.</p><p>Stratification aims to reduce sampling variability without silently dropping high-noise timesteps. Variation in logged loss or gradient norm during training is also affected by changing parameters, so these curves are <b>not a fixed-weight estimator-variance test</b>. Interpret held-out corruption fitting and generated-image score transfer separately.</p>'
    dpo_rows=[];dpo_training_rows=[]
    for arm,a in dpo['arms'].items():
        tr=a.get('training')
        if tr:dpo_training_rows.append([arm,tr['updates'],fmt(tr['fraction_updates_all_8_bins_once']),fmt(tr['mean_distinct_timestep_bins']),fmt(tr['median_seconds_per_update']),fmt(tr['total_update_seconds'])])
        for split in ['train','development']:
            n=a['noise_evaluation'].get(split,{});g=a['generation'].get(split,{})
            if n or g:dpo_rows.append([arm,split,n.get('pair_draws','pending'),fmt(n.get('mean_loss')),fmt(n.get('draw_accuracy')),fmt(n.get('mc_pair_accuracy')),str(g.get('images','pending'))+' / '+str(g.get('prompts','pending')),fmt(g.get('mean_change')),fmt(g.get('mean_absolute_change')),fmt(g.get('win_fraction'))])
    body+=table(['Arm','Updates','Fraction: all 8 bins once','Mean distinct bins/update','Median seconds/update','Recorded update seconds'],dpo_training_rows)
    body+=table(['Arm','Panel','Noise pair-draws','Held-out noise loss','Draw accuracy','MC pair accuracy','Generation images/prompts','Mean generation Δ','Mean absolute generation Δ','Image win fraction'],dpo_rows)
    if dpo['complete'] and all('development' in dpo['arms'][arm]['generation'] and 'development' in dpo['arms'][arm]['noise_evaluation'] for arm in ['iid','stratified']):
        di=dpo['arms']['iid'];ds=dpo['arms']['stratified']
        body+=f'<p><b>Stratification did not improve this completed control.</b> IID versus stratified development noise losses are {fmt(di["noise_evaluation"]["development"]["mean_loss"],6)} / {fmt(ds["noise_evaluation"]["development"]["mean_loss"],6)}; generated-image mean changes are {fmt(di["generation"]["development"]["mean_change"],6)} / {fmt(ds["generation"]["development"]["mean_change"],6)}. This single four-prompt development comparison does not support timestep stratification as the remedy, and it does not establish that stratification is generally worse.</p>'
    prompt_rows=[];timestep_rows=[]
    for arm,a in dpo['arms'].items():
        for split,n in a['noise_evaluation'].items():
            gen=a['generation'].get(split,{})
            for p in n['per_prompt']:
                prompt_rows.append([arm,split,p['pid'],fmt(p['mean_loss']),fmt(p['mean_logit']),fmt(gen.get('per_prompt_change',{}).get(p['pid']))])
            for b in n['per_timestep_bin']:
                timestep_rows.append([arm,split,b['bin'],b['pair_draws'],fmt(b['mean_loss']),fmt(b['mean_logit'])])
    if prompt_rows:body+='<h3>Prompt-level fitting and transfer</h3>'+table(['Arm','Panel','Prompt','Mean noise loss','Mean noise logit','Mean generation Δ'],prompt_rows)
    if timestep_rows:body+='<details><summary>Noise evaluation by timestep stratum</summary>'+table(['Arm','Panel','Timestep bin','Pair-draws','Mean loss','Mean logit'],timestep_rows)+'</details>'
    if dpo_figure:body+='<img class="figure" alt="DPO IID versus timestep stratification control" src="data:image/png;base64,'+base64.b64encode(dpo_figure.read_bytes()).decode()+'">'
    body+='<p>Each complete DPO generation panel contains 16 images from four prompts. Eight noise draws per pair are correlated evidence about that pair, not eight independent preferences. One trained adapter per arm and four development prompts cannot establish a reliable quality fix. The preprocessing-protocol provenance caveat above applies to patched execution records; raw identifiers remain preserved.</p>'
    body+='<h2>Frozen-base generation quality</h2><p>This diagnostic checks whether the cheap 256-pixel, 10-step sampling setup itself limits the starting images. It compares 256 versus 512 pixels and 10 versus 30 DDIM steps at guidance 7.5, with no adapter training. The four development prompts and four seed identifiers per prompt are shared. Changing resolution changes the latent tensor and trajectory, so these are <b>not the same spatial noise or image content across resolutions</b>. Score gains alone cannot establish object fidelity or human preference.</p>'
    quality_check=quality['reproduction_check']
    if quality_check:body+=table(['Historical baseline images','Maximum score difference','Tolerance','Passed'],[[quality_check.get('images'),fmt(quality_check.get('max_abs_score_difference')),fmt(quality_check.get('tolerance')),fmt(quality_check.get('passed'))]])
    body+=table(['Resolution','DDIM steps','Images / prompts','Complete panel','Mean PickScore','Mean Δ vs 256/10','Median Δ','Image win fraction','Seconds/image','Per-prompt Δ'],[[r['resolution'],r['ddim_steps'],str(r['images'])+' / '+str(r['prompts']),fmt(r['complete_panel']),fmt(r['mean_score'],6),fmt(r['mean_change'],6),fmt(r['median_change'],6),fmt(r['win_fraction']),fmt(r['mean_seconds_per_image']),', '.join(f'{pid}: {fmt(v,6)}' for pid,v in r['per_prompt_change'].items())] for r in quality['panels']])
    if quality_figure:body+='<img class="figure" alt="Frozen base resolution and sampling-step score and runtime comparison" src="data:image/png;base64,'+base64.b64encode(quality_figure.read_bytes()).decode()+'">'
    if quality['failure']:body+='<p class="pending">Baseline-quality run recorded a failure:</p><pre>'+escape(json.dumps(quality['failure'],indent=2))+'</pre>'
    body+='<p>This repeated development panel is a pipeline check, not a fresh held-out benchmark. Measured effects and visual examples support decisions about this tested setup; they do not establish universal settings. Preference training at one resolution and evaluation at another would require a separate transfer test.</p>'
    quality_examples=HERE/'baseline-quality-examples.png'
    if quality_examples.exists():
        body+='<h3>Predetermined baseline examples</h3><p>The first seed for each of the four prompts was selected in advance, without ranking images by score.</p><a href="baseline-quality-examples.png"><img class="figure" alt="Frozen base images at each resolution and sampling length" src="data:image/png;base64,'+base64.b64encode(quality_examples.read_bytes()).decode()+'"></a>'
    body+='<h2>Confirmation on original public development prompts</h2><p>This control uses 32 text-reviewed prompts from the original 200-prompt development pool, selected in stable hash order after content exclusions and without image-score selection. The pool is held out from this project’s fine-tuning but comes from the <b>Pick-a-Pic training split</b>; it is not the dataset’s official test split. The filtered subset is not representative of the unfiltered 200 prompts and was not a pristine final test set.</p><p>The same fixed IID-DPO adapter, trained for 64 updates on four handwritten training prompts, is evaluated at 256 and 512 pixels with <b>10 DDIM steps and guidance 7.5 in both</b>. It is not the unavailable original 1000-prompt production adapter. Base and DPO within each configuration share exact latent noise; across resolutions the noise tensor shape and sampling trajectory change. There is one image per prompt and configuration.</p>'
    body+=table(['Condition','Resolution','DDIM steps','Images / prompts','Complete panel','Mean PickScore','Median PickScore','Seconds/image'],[[r['arm'],r['resolution'],r['ddim_steps'],str(r['images'])+' / '+str(r['prompts']),fmt(r['complete_panel']),fmt(r['mean_score'],6),fmt(r['median_score'],6),fmt(r['mean_seconds_per_image'])] for r in public['conditions']])
    public_names={'base_512_minus_256':'Base: 512 minus 256 pixels','dpo_256':'DPO minus base at 256 pixels','dpo_512':'DPO minus base at 512 pixels'}
    body+=table(['Comparison (all 10 steps)','Prompts','Complete panel','Mean Δ','Median Δ','Mean absolute Δ','Wins / prompts','Win fraction','Noise pairing','Mean Δ excluding two similar lyric prompts'],[[public_names[r['name']],r['prompts'],fmt(r['complete_panel']),fmt(r['mean_delta'],6),fmt(r['median_delta'],6),fmt(r['mean_absolute_delta'],6),str(r['win_count'])+' / '+str(r['prompts']),fmt(r['win_fraction']),fmt(r['noise_pairing_passed']) if r['requires_identical_noise'] else 'Different latent shapes by design',fmt(r['without_two_similar_lyric_prompts']['mean_delta'],6)] for r in public['effects']])
    if public_figure:body+='<img class="figure" alt="Public 32-prompt resolution confirmation, fixed-adapter paired effects, and measured inference time" src="data:image/png;base64,'+base64.b64encode(public_figure.read_bytes()).decode()+'">'
    body+='<p>Dots represent individual prompt/seed differences; diamonds mark means. The tables are descriptive: one trained adapter and one seed per prompt do not measure training-seed or generation-seed uncertainty. Two prompts (1004 and 1005) contain closely similar lyric passages, so 32 records are not necessarily 32 independent semantic examples. Their omission is shown as a sensitivity check, not a new selected benchmark. No confidence interval is used to imply an unfiltered-pool or algorithm-population benefit.</p>'
    pp=public['provenance'];pm=pp.get('prompt_manifest',{})
    if pp:body+=table(['Provenance / check','Value'],[['Reviewed prompt manifest SHA256',pp.get('prompt_manifest_sha256')],['Original source manifest SHA256',pm.get('source',{}).get('manifest_sha256')],['Loaded adapter file SHA256',pp.get('adapter_file_sha256')],['Source models.py SHA256',pp.get('source_models_sha256')],['Recomputed GPU-summary checks',str(public['source_summary_checks'])+' / '+fmt(public['source_summary_checks_passed'])],['Completed all 128 images and validation checks',fmt(public['complete_run'])]])
    if public['validation_errors']:body+='<p class="pending">Public confirmation validation issues:</p><pre>'+escape(json.dumps(public['validation_errors'],indent=2))+'</pre>'
    if public['failure']:body+='<p class="pending">Public confirmation run failure:</p><pre>'+escape(json.dumps(public['failure'],indent=2))+'</pre>'
    body+='<p><a href="public-confirmation-prompts.json">Reviewed prompt manifest</a> · <a href="public-confirmation-exclusions.json">Excluded IDs and reasons</a> · <a href="collected/results/public-confirmation/records.json">All paired scores and timings</a> · <a href="collected/results/public-confirmation/provenance.json">Execution provenance</a></p>'
    if public['complete_run']:
        pb=public_effects['base_512_minus_256'];p256=public_effects['dpo_256'];p512=public_effects['dpo_512']
        body+='<h2>Next implementation priorities</h2>'
        if pb['mean_delta']>0 and pb['median_delta']>0 and pb['win_fraction']>.5:
            body+=f'<p><b>Establish the 512-pixel baseline before investing in more preference training.</b> On these 32 filtered public prompts, its base-score change is {fmt(pb["mean_delta"],6)}, with median {fmt(pb["median_delta"],6)} and {pb["win_count"]}/32 wins at the same step count. Rebuild resolution-dependent teacher/student preprocessing, latent, feature, and geometry caches under the correct configuration and preprocessing protocol; do not reuse 256-pixel caches as if their data were unchanged.</p>'
        else:
            body+='<p>The public panel does not support a broad resolution change from its mean, median, and win count together. Retain the per-prompt comparison and validate the intended deployment distribution before changing the baseline.</p>'
        body+=f'<p><b>Broaden DPO training coverage and validate transfer separately.</b> This four-prompt-trained adapter has mean effects {fmt(p256["mean_delta"],6)} at 256 pixels and {fmt(p512["mean_delta"],6)} at 512 pixels. A stronger base sampler is not proof that the preference update is better. The next training comparison should include many distinct training prompts, independent adapter replicas, and a held-out prompt panel with multiple generation seeds. This diagnostic does not establish how the unavailable production adapter behaves.</p>'
        body+='<p><b>Keep the demonstrated numerical repair, and separate unresolved problems.</b> The deterministic resize repair addresses backward repeatability. Increasing resolution does not demonstrate a cure for full-sampler gradient amplification. The initial four-prompt factorial did not establish 30 steps as superior at 512 pixels; this public confirmation holds both arms at 10 steps and cannot rank 10 versus 30 steps.</p>'
    body+='<h2>Decision limits</h2><ul>'+''.join('<li>'+escape(s)+'</li>' for s in summary['limits'])+'</ul>'
    body+='<p>The deterministic resize repair and cache invalidation have direct reproducibility and compatibility tests. Objective, guidance, and sampling changes still need a larger held-out prompt panel and training replicas before claiming better preference learning. Stable local derivatives, improved fitting loss, and single-seed reward gains answer different questions.</p>'
    body+='<h2>Verified code repair</h2><p>The portable patch changes deterministic preprocessing and strict cache identities. It passed 93 relevant CPU tests and applies cleanly to source commit 80b2f3a5. Non-strict protocol fingerprints are preserved. The clean diagnostic copy contains the changes; the paused user checkout merge was not modified or pushed.</p><p><a href="deterministic-resize-with-tests.patch">Code and regression-test patch</a> · <a href="patch-validation.json">Validation receipt</a> · <a href="tested-code-manifest.json">Exact GPU code provenance</a></p>'
    body+='<h2>Artifacts</h2><p><a href="report-summary.json">Machine-readable report summary</a> · <a href="root-cause-diagnostics.png">Standalone scientific figure</a> · <a href="transfer-analysis.json">Earlier DPO transfer analysis</a></p>'
    if WARNINGS:body+='<p class="pending">Read warnings: '+escape('; '.join(WARNINGS))+'</p>'
    document='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Preference-learning GPU root-cause diagnostics</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17313e;max-width:1320px;margin:36px auto;padding:0 24px}h1,h2{line-height:1.2}h2{margin-top:34px}.meta{color:#657681}.callout{background:#edf5f7;padding:16px;border-left:4px solid #007c91}.pending{color:#805922}.figure{width:100%;margin:24px 0}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{padding:9px 11px;border-bottom:1px solid #dae4e8;text-align:left;vertical-align:top}th{background:#edf4f6}pre{font:12px/1.5 ui-monospace,monospace;background:#f4f7f8;padding:14px;overflow:auto}a{color:#006e85}</style></head><body>'+body+'</body></html>'
    (HERE/'root-cause-report.html').write_text(document)
    print(json.dumps(dict(report=str(HERE/'root-cause-report.html'),figure=str(figure),precision_cases=len(precision),cfg_images=len(cfg),cfg_complete_panels=len(usable),adam_updates=len(adam),adam_source=adam_source,resize_repeats=len(resize),dpo_updates=len(dpo['training_records']),public_confirmation_images=public['records'],public_confirmation_complete=public['complete_run'],warnings=WARNINGS),indent=2))

if __name__=='__main__':main()
