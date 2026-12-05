"""Independent checks for secondary FULL10-gradient OT at real Adam lr1e-8.

The primary experiment remains FULL10/lr1e-5/lambda.01. The tail2/lr1e-5 run is
a separate surrogate-gradient control. This control's rate was selected using
the fixed training-objective scale sweep, never held-out scores.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def errors(a,b):
    a,b=a.double(),b.double()
    return {'maximum_absolute':float((a-b).abs().max()),
            'relative_l2':float((a-b).norm()/b.norm()) if b.norm() else float((a-b).norm())}


def frozen_feature_objective(features,refs,targets,geometry):
    """Re-evaluate saved GPU features in CPU float64; do not rerun the generator."""
    import torch
    code=Path(__file__).resolve().parents[1]/'gpu-diagnostics-20261203/code'
    sys.path.insert(0,str(code))
    from distillation.transport import Transport,preservation
    transport=Transport(.05);ts=[];ps=[]
    for i,(f,ref,target) in enumerate(zip(features,refs,targets)):
        # Keep a local scope: GeomLoss changes the global grad-enabled flag.
        with torch.no_grad():
            ts.append(float(transport(f.double()[None],target.double()[None],geometry,torch.tensor([i])).detach()))
        with torch.no_grad():
            ps.append(float(preservation(f.double(),ref.double(),geometry['U'])))
    t,p=statistics.mean(ts),statistics.mean(ps)
    return {'transport':t,'preservation':p,'total':t+.01*p}


def replay_adam(before,after,gradient,delta,learning_rate=1e-8):
    import torch
    params=[torch.nn.Parameter(p.clone()) for p in before['parameters']]
    optimizer=torch.optim.AdamW(params,lr=learning_rate,weight_decay=0)
    optimizer.load_state_dict(copy.deepcopy(before['optimizer']))
    if any(g['lr']!=learning_rate or g['weight_decay']!=0 for g in optimizer.param_groups):
        raise ValueError('Wrong restored optimizer configuration')
    sizes=[p.numel() for p in params]
    for p,g in zip(params,gradient.split(sizes)):
        p.grad=g.reshape(p.shape).clone()
    raw=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    optimizer.step()
    actual_delta=torch.cat([(p.detach()-old).flatten() for p,old in zip(params,before['parameters'])])
    actual=optimizer.state_dict()
    steps=[float(v['step']) for v in actual['state'].values()]
    expected_steps=[float(v['step']) for v in after['optimizer']['state'].values()]
    if steps!=expected_steps:
        raise ValueError('Adam counters differ from recorded control checkpoint')
    result={'raw_gradient_norm':raw,'displacement':errors(actual_delta,delta),
            'parameters':errors(torch.cat([p.detach().flatten() for p in params]),torch.cat([p.flatten() for p in after['parameters']])),
            'adam_steps':sorted(set(steps))}
    for name in ('exp_avg','exp_avg_sq'):
        a=torch.cat([s[name].flatten() for s in actual['state'].values()])
        b=torch.cat([s[name].flatten() for s in after['optimizer']['state'].values()])
        result[name]=errors(a,b)
    actual_parameters=torch.cat([p.detach().flatten() for p in params])
    expected_parameters=torch.cat([p.flatten() for p in after['parameters']])
    spacing=(torch.nextafter(expected_parameters,torch.full_like(expected_parameters,float('inf')))-expected_parameters).double()
    parameter_error=(actual_parameters.double()-expected_parameters.double()).abs()
    spacing_ratios=parameter_error/spacing
    worst_spacing_index=int(spacing_ratios.argmax())
    result['fp32_parameter_spacing_comparison']={
        'different_parameter_coordinates':int(torch.count_nonzero(parameter_error)),
        'maximum_error_over_next_representable_parameter_spacing':float(spacing_ratios.max()),
        'worst_spacing_coordinate':{'flat_index':worst_spacing_index,
            'expected_value':float(expected_parameters[worst_spacing_index]),
            'cpu_value':float(actual_parameters[worst_spacing_index]),
            'absolute_error':float(parameter_error[worst_spacing_index]),
            'next_representable_spacing':float(spacing[worst_spacing_index])},
        'meaning':'Absolute parameter discrepancy divided by spacing to the next larger representable float. This is a spacing diagnostic, not an exact signed integer ULP distance across zero or powers of two.'}
    result['original_strict_relative_reference_checks']={
        'threshold':1e-5,
        'displacement_passes':result['displacement']['relative_l2']<1e-5,
        'exp_avg_passes':result['exp_avg']['relative_l2']<1e-5,
        'exp_avg_sq_passes':result['exp_avg_sq']['relative_l2']<1e-5,
        'note':'Preserve the original CPU replay relative-error reference and explicitly report any exceedance. Absolute/spacing evidence adds context and does not override these flags.'}
    result['interpretation_note']='CPU-vs-GPU FP32 execution. Tiny A-factor updates can cross parameter rounding thresholds, so relative displacement discrepancy alone is not a pass/fail test. Assess absolute parameter errors, spacing, counters and moment errors together.'
    return result


def summarize(source,primary):
    import torch
    result={'scope':__doc__,'source':str(source.resolve()),'primary':str(primary.resolve()),
            'updates':[],'paired_evaluations':[],'optimizer_replays':[]}
    if not (source/'provenance.json').exists():
        return {**result,'status':'waiting_for_provenance'}
    provenance=read(source/'provenance.json')
    for name,expected in provenance['source_file_hashes'].items():
        if hashlib.sha256((primary/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Primary source artifact changed: {name}')
    if provenance['config']['gradient_steps']!=10 or provenance['config']['learning_rate']!=1e-8 or provenance['preservation_weight']!=.01:
        raise ValueError('Not the declared full-gradient small-step control')
    result['primary_source_hashes_match']=True
    result['complete']=read(source/'complete.json') if (source/'complete.json').exists() else None
    result['status']='complete' if result['complete'] else 'partial'
    load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    if (source/'resume-provenance.json').exists():
        resume=read(source/'resume-provenance.json')
        for name,expected in resume['protected_existing_artifact_hashes'].items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Protected pre-resume artifact changed: {name}')
        result['resume_provenance']=resume
        result['protected_pre_resume_artifact_hashes_match']=True
        resumed_features=source/'resume-validated-step1-features.pt'
        if resumed_features.exists():
            old=load(source/'full10-lr1e-8-lambda0.01-step1-after-features.pt')['features']
            new=load(resumed_features)['features']
            if len(old)!=len(new) or not all(torch.equal(a,b) for a,b in zip(old,new)):
                raise ValueError('Resumed point differs from saved step1 features')
            result['resume_step1_features_independently_bitwise_equal']=True
    fixed=load(primary/'fixed-inputs.pt')
    bank=load(primary/'geometry.pt')
    double_geometry={k:bank[k].double() for k in ('U','root')}
    if provenance['train_seeds']!=fixed['train_seeds'] or provenance['heldout_seeds']!=fixed['heldout_seeds']:
        raise ValueError('Control changed fixed training or held-out noise seeds')
    baseline=read(primary/'updates/common-step1.json')['before']
    result['initial_objective']=baseline['transport']+.01*baseline['preservation']
    first_label='full10-lr1e-8-lambda0.01-step1'
    original_gradient=load(primary/'common-step1-parameter-gradients.pt')['vectors'][0]
    original_delta=load(primary/'common-step1-adam-displacement.pt')['delta']
    if (source/'initial-validation.json').exists():
        result['reported_initial_validation']=read(source/'initial-validation.json')
    if (source/'baseline-reproduced-features.pt').exists():
        features=load(source/'baseline-reproduced-features.pt')['features']
        if len(features)!=len(fixed['original_train_features']) or not all(torch.equal(a,b) for a,b in zip(features,fixed['original_train_features'])):
            raise ValueError('Reproduced baseline feature bank is not bitwise identical')
        result['baseline_features_independently_bitwise_equal']=True
    initial_state=load(source/'initial-training-state.pt') if (source/'initial-training-state.pt').exists() else None
    if initial_state is not None:
        endpoint=load(primary/'shared-step1-state.pt')['parameters']
        initial=[p-d.reshape(p.shape) for p,d in zip(endpoint,original_delta.split([p.numel() for p in endpoint]))]
        if len(initial)!=len(initial_state['parameters']) or not all(torch.equal(a,b) for a,b in zip(initial,initial_state['parameters'])):
            raise ValueError('Fresh initial parameters differ from primary')
        if initial_state['optimizer']['state']:
            raise ValueError('Initial Adam state was not empty')
        result['initial_parameters_exact_and_adam_empty']=True
    for step in range(1,4):
        label=f'full10-lr1e-8-lambda0.01-step{step}'
        gradient_path=source/f'{label}-parameter-gradients.pt'
        delta_path=source/f'{label}-adam-displacement.pt'
        update_path=source/f'updates/{label}.json'
        if not gradient_path.exists() or not delta_path.exists():
            continue
        saved=load(gradient_path);g=saved['vectors'][0];delta=load(delta_path)['delta']
        prediction=float(g.double()@delta.double())
        if step==1:
            if not torch.equal(g,original_gradient):raise ValueError('Reused first full gradient differs')
            result['first_reused_gradient_independently_exact']=True
            result['first_real_adam_vs_interpolated_original']=errors(delta,.001*original_delta)
        if update_path.exists():
            update=read(update_path)
            if abs(prediction-update['full_gradient_dot_actual_delta'])>1e-10:
                raise ValueError('Recorded directional prediction disagrees with saved full gradient and actual delta')
            before,after=update['before'],update['after']
            result['updates'].append({'label':label,'step':step,
                'actual_change':{k:after[k]-before[k] for k in ('transport','preservation','total')},
                'full_gradient_dot_actual_delta_verified':prediction,'actual_parameter_update_norm':float(delta.double().norm()),
                'before':before,'after':after,'objective_change_from_initial':after['total']-result['initial_objective'],
                'per_prompt_directional_contributions':[float(v[0].double()@delta.double()) for v in saved['per_prompt_vectors']],
                'gradient_kind':'All10 differentiated steps; full-objective first-order prediction, not tail surrogate.'})
            before_features=source/f'resume-artifacts/{label}-before-features.pt'
            if not before_features.exists():before_features=source/f'{label}-before-features.pt'
            after_features=source/f'{label}-after-features.pt'
            if before_features.exists() and after_features.exists():
                bv=frozen_feature_objective(load(before_features)['features'],fixed['original_train_features'],bank['teacher_features'],double_geometry)
                av=frozen_feature_objective(load(after_features)['features'],fixed['original_train_features'],bank['teacher_features'],double_geometry)
                result['updates'][-1]['cpu_float64_frozen_feature_objective']={
                    'before':bv,'after':av,'change':{k:av[k]-bv[k] for k in bv},
                    'scope':'Re-evaluates the fixed saved FP32-generated features and geometry in CPU float64. This checks objective arithmetic, not FP64 generator execution or parameter gradients.'}
        before_path=source/'initial-training-state.pt' if step==1 else source/f'adapters/full10-lr1e-8-lambda0.01-step{step-1}/training-state.pt'
        after_path=source/f'adapters/{label}/training-state.pt'
        if before_path.exists() and after_path.exists():
            result['optimizer_replays'].append({'label':label,**replay_adam(load(before_path),load(after_path),g,delta)})
    for split in ('training','heldout-noise'):
        base={(r['prompt_id'],r['seed']):r['score'] for r in read(primary/f'evaluations/base-{split}.json')['records']}
        for path in sorted((source/'evaluations').glob(f'full10-*-{split}.json')):
            evaluation=read(path);rows=evaluation['records'];keys=[(r['prompt_id'],r['seed']) for r in rows]
            if set(keys)!=set(base) or len(keys)!=len(set(keys)):
                raise ValueError('Unpaired or duplicated evaluation image identities')
            gains={str(pid):statistics.mean(r['score']-base[pid,r['seed']] for r in rows if r['prompt_id']==pid) for pid in sorted({k[0] for k in keys})}
            result['paired_evaluations'].append({'label':evaluation['label'],'split':split,'images':len(rows),
                'equal_prompt_mean_score_gain':statistics.mean(gains.values()),'per_prompt_score_gain':gains,
                'scope':'New noise on the same4 fitted prompts' if split=='heldout-noise' else 'Fixed100-image training batch'})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('primary',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.source,args.primary),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
