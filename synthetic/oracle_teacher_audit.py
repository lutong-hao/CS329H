"""Teacher-source intervention: exact target samples, frozen archived student/reward/geometry.

Run only on the remote VM. Uses the archived adaptation loop unchanged. All
teacher-source comparisons share the original learned-teacher normalization.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import torch
from .benchmark import Evaluator, tensor_hash
from .dpo_style_ablation import ArchivedSeed
from .efficiency import ValidationEvaluator
from .run import checkpoint, fingerprint, load_state, save_json
from .style_reward_rank import ExperimentSeed, Limits, trajectory
from .overnight import path_name
from .transport import Transport


def read(p): return json.loads(Path(p).read_text())
def hashes(s):
    return dict(student=fingerprint(s.original), reward=fingerprint(s.reward),
                geometry=tensor_hash([s.data['geometry'][k] for k in ['U','H','Hc','root']]),
                student_test=tensor_hash([s.data['test']['original'],s.data['test']['noise'],s.data['test']['original_fresh']]),
                student_validation=tensor_hash([s.data['val_original'],s.data['val_noise']]))


def gate_stats(world, generated, reference, target_pi, gate):
    actual, target = world.stats(generated,world.contexts['val']), world.stats(reference,world.contexts['val'])
    tv=.5*sum(abs(a-b) for a,b in zip(actual['style_frequencies'],target_pi))
    variance=actual['content_variance']/target['content_variance']
    distance=actual['style_distance_to_catalog']/target['style_distance_to_catalog']
    lo,hi=gate['content_variance_ratio']
    return dict(generated=actual,population_sample=target,style_tv=tv,content_variance_ratio=variance,
                style_distance_ratio=distance,passed=tv<=gate['max_style_tv'] and lo<=variance<=hi and distance<=gate['max_style_distance_ratio'])


def one(task):
    archive, legacy, out, styles, seed, mode = task
    archive,legacy,out=map(Path,[archive,legacy,out])
    folder=out/f'styles{styles}_rank8'/f'seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
    archive_seed=ArchivedSeed(archive,legacy,styles,seed,folder,4 if styles==3 else 1)
    s=ExperimentSeed.__new__(ExperimentSeed)
    vars(s).update(vars(archive_seed))
    s.plan=dict(read(archive/'protocol.json')['plan'],save_outputs=True)
    s.transport=Transport(s.cfg['epsilon'])
    old_data=s.data
    before=hashes(s)
    old_test=s.test
    common=dict(original_reward=old_test.original_stats['true_utility'],teacher_reward=old_test.teacher_stats['true_utility'],
                reward_gap=old_test.teacher_stats['true_utility']-old_test.original_stats['true_utility'],
                preservation_denominator=old_test.preservation_denominator)
    save_json(folder/'common-normalization.json',common)
    limits=Limits(folder,1.8,2.)
    started=time.monotonic()
    if mode=='preflight':
        replay=[]
        for method in s.plan['methods']:
            spec=dict(method=method,lr=s.plan['adapt_lr'],**{'lambda':.1})
            row=trajectory(s,spec,folder/'replay'/path_name(spec),limits)
            prior=read(archive/f'styles{styles}_rank8'/f'seed{seed}'/'conditions/learned/runs'/path_name(spec)/'metrics.json')
            diffs={k:abs(row['test'][k]-prior['test'][k]) for k in ['true_utility','normalized_preservation_error','teacher_gap_closed']}
            assert max(diffs.values())<1e-4,(styles,seed,method,diffs)
            replay.append(dict(method=method,absolute_differences=diffs))
        assert hashes(s)==before
        result=dict(status='passed',styles=styles,seed=seed,replay=replay,fixed_hashes=before,seconds=time.monotonic()-started)
        save_json(folder/'preflight.json',result)
        return result
    assert read(folder/'preflight.json')['status']=='passed'
    def exact(contexts,n,salt):
        with torch.random.fork_rng(),torch.no_grad():
            torch.manual_seed(seed+salt)
            return s.world.sample(contexts,'teacher',n)
    ref_path=folder/'oracle-references.pt'
    if ref_path.exists():
        data=load_state(ref_path,'cpu')
    else:
        data=dict(old_data)
        # Only teacher samples change. Do not refit geometry, reward, or student.
        data['bank']=exact(s.world.contexts['train'],old_data['bank'].shape[1],53101)
        data['val_teacher']=exact(s.world.contexts['val'],old_data['val_teacher'].shape[1],53103)
        data['test']=dict(old_data['test'])
        data['test']['teacher']=exact(s.world.contexts['test'],old_test.n,51601)
        data['test']['teacher_fresh']=exact(s.world.contexts['test'],old_test.n,51602)
        # Preferences are irrelevant to OT here and remain in the original archive.
        data={k:v for k,v in data.items() if k not in ['pairs','val_pairs']}
        checkpoint(ref_path,data)
    s.data=data
    s.test=Evaluator(s.world,s.original,None,s.cfg,data['geometry']['U'],s.cfg['eval_samples'],128,reference_bank=data['test'])
    s.val=ValidationEvaluator(s.world.contexts['val'],data['val_original'],data['val_teacher'],data['val_noise'],s.cfg,data['geometry']['U'],128,s.reward)
    assert hashes(s)==before
    gate=read('configs/cloud_64d_continue.json')['generator_gate']
    diagnostic=gate_stats(s.world,exact(s.world.contexts['val'],s.cfg['eval_samples'],54101),
                          exact(s.world.contexts['val'],s.cfg['eval_samples'],54102),s.cfg['teacher_style'],gate)
    old_readiness=read(archive/f'styles{styles}_rank8'/f'seed{seed}'/'readiness.json')
    audit=dict(teacher=diagnostic,student=old_readiness['student'],
               teacher_utility_gap=diagnostic['generated']['true_utility']-old_readiness['student']['generated']['true_utility'])
    audit['passed']=diagnostic['passed'] and audit['student']['passed'] and audit['teacher_utility_gap']>0
    c=s.world.contexts['test']; scores=c@s.world.A@s.world.content.T
    expected=(scores*(s.cfg['beta_teacher']*scores).softmax(-1)).sum(-1).mean().item()
    audit.update(exact_target_by_construction=True,analytic_teacher_test_reward=expected,
                 sampled_teacher_test_reward=s.test.teacher_stats['true_utility'],
                 old_teacher_test_reward=common['teacher_reward'],fixed_hashes=before,
                 new_bank_hash=tensor_hash([data['bank']]),old_bank_hash=tensor_hash([old_data['bank']]),
                 oracle_preservation_denominator=s.test.preservation_denominator,
                 common_normalization=common)
    # Separate errors within the style plane from nuisance-complement noise.
    def catalog_components(x):
        plane=s.world.Q[:,s.cfg['rank']:s.cfg['rank']+2]
        z=x@plane; centers=s.world.styles@plane
        plane_error=(z[...,None,:]-centers).square().sum(-1).min(-1).values.mean().item()
        offplane=(x@s.world.Q[:,s.cfg['rank']+2:]).square().sum(-1).mean().item()
        return dict(style_plane_squared_error=plane_error,offplane_squared_error=offplane,
                    total_style_distance=plane_error+offplane)
    audit['test_style_error_decomposition']={name:catalog_components(x) for name,x in
        [('learned_teacher',old_test.teacher),('exact_teacher',s.test.teacher),('fixed_student',s.test.original)]}
    save_json(folder/'oracle-audit.json',audit)
    rows=[]; verify=[]
    for lam in s.plan['lambdas']:
        for method in s.plan['methods']:
            spec=dict(method=method,lr=s.plan['adapt_lr'],**{'lambda':lam})
            dest=folder/'runs'/path_name(spec)
            row=trajectory(s,spec,dest,limits)
            outputs=load_state(dest/'outputs.pt','cpu')
            measured=s.test.measure(outputs['test'])
            diffs={k:abs(measured[k]-row['test'][k]) for k in ['true_utility','original_other_sw2_squared','normalized_preservation_error','teacher_gap_closed']}
            assert max(diffs.values())<1e-6,diffs
            # Common axes freeze both denominators at the learned-teacher control.
            row['common_test']=dict(true_utility=measured['true_utility'],preservation_raw=measured['original_other_sw2_squared'],
                 teacher_gap_closed=(measured['true_utility']-common['original_reward'])/common['reward_gap'],
                 normalized_preservation_error=measured['original_other_sw2_squared']/common['preservation_denominator'])
            row.update(world=f'styles{styles}_rank8',teacher_source='exact_target',geometry='archived_frozen')
            save_json(dest/'metrics.json',row)
            rows.append(row); verify.append(dict(spec=spec,absolute_differences=diffs))
            save_json(folder/'status.json',dict(status='running',completed=len(rows),total=38,seconds=time.monotonic()-started))
            print(json.dumps(dict(styles=styles,seed=seed,completed=len(rows),seconds=time.monotonic()-started)),flush=True)
    assert hashes(s)==before
    save_json(folder/'verification.json',dict(status='passed',fixed_hashes=before,endpoints_recomputed=len(verify),checks=verify))
    save_json(folder/'status.json',dict(status='completed',completed=len(rows),total=38,seconds=time.monotonic()-started))
    return dict(styles=styles,seed=seed,seconds=time.monotonic()-started)


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--legacy',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['preflight','run'],required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    tasks=[(a.archive,a.legacy,str(a.out),styles,seed,a.mode) for styles in [3,8] for seed in range(4)]
    protocol=dict(styles=[3,8],seeds=list(range(4)),methods=['preference','projected_isotropic'],
                  oracle_endpoints=304,replay_endpoints=16,updates=400,workers=8,threads_per_worker_by_styles={'3':4,'8':1},
                  intervention='Replace only teacher train/validation/test draws with exact World.sample target draws; archived student, learned reward and geometry fixed.',
                  metric_policy='Common axes use the original learned-teacher denominators for both sources. Also retain raw endpoints and oracle-specific normalized metrics. Interpolate only within each seed measured support.',
                  seed_policy='Retain all four seeds; no filtering by gates or outcomes.',mkl_cbwr=os.environ.get('MKL_CBWR'))
    save_json(a.out/'protocol.json',protocol)
    archived=read(Path(a.archive)/'protocol.json')
    checks={k:hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in archived['source_sha256'].items()}
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    save_json(a.out/'original-source-verification.json',dict(status='passed',files=checks))
    started=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(one,tasks))
    save_json(a.out/(a.mode+'-complete.json'),dict(status='completed',seconds=time.monotonic()-started,workers=results))
    if a.mode=='run':
        rows=[read(f) for f in sorted(a.out.glob('styles*/seed*/runs/*/metrics.json'))]
        assert len(rows)==304
        save_json(a.out/'metrics.json',dict(status='completed',rows=rows))
if __name__=='__main__': main()
