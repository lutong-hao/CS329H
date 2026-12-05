"""Controlled local study of reward quality and current-student geometry refresh.

The fixed branch is the original proposal. Refresh branches change its frozen
anchor/geometry assumption, while retaining its OT loss and preservation penalty.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
from pathlib import Path
import platform
import resource
import time

import torch
from torch import nn

from .benchmark import Evaluator, tensor_hash
from .focused import preference_pool, train_reward, geometry_diagnostics
from .models import Denoiser, freeze
from .run import Log, adapt, checkpoint, draw_model, fingerprint, load_state, reward_stats, save_json
from .transport import fit_geometry, reward_gradients
from .world import World


def broad_world(world, contexts, noise):
    """Additional training contexts and support; preserve the held-out contexts.

    Only the synthetic comparison oracle sees the true reward. Labels are drawn
    AFTER sampling the noisier items, rather than reusing their unperturbed labels.
    """
    result = copy.copy(world)
    result.cfg = dict(world.cfg, item_noise=noise)
    result.contexts = dict(world.contexts)
    generator = torch.Generator().manual_seed(world.cfg['seed'] + 2501)
    extra = torch.randn(contexts-len(world.contexts['train']), world.cfg['dim'], generator=generator)
    result.contexts['train'] = torch.cat([world.contexts['train'], extra])
    return result


def quality(model, data):
    """Truth-based calibration audit, never a fitting or selection objective."""
    result = reward_stats(model, data)
    c, a, b, _, p = data
    with torch.no_grad():
        logits = torch.cat([model(a[i:i+1024],c[i:i+1024])-model(b[i:i+1024],c[i:i+1024])
                            for i in range(0,len(c),1024)])
        bayes = nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),p)
        result['expected_excess_nll'] = (nn.functional.binary_cross_entropy_with_logits(logits,p)-bayes).item()
        result['probability_rmse'] = (logits.sigmoid()-p).square().mean().sqrt().item()
    return result


def gradient_quality(world, reward, x, c, k):
    geometry, result = geometry_diagnostics(world, reward, x, c, k)
    g = reward_gradients(reward, x, c)
    truth = (c @ world.A)[:,None].expand_as(g)
    result['gradient_relative_mse'] = ((g-truth).square().sum()/truth.square().sum()).item()
    return result


def generated_pairs(world, x, c, seed):
    assert x.shape[1] % 2 == 0
    a, b = x[:,0::2].reshape(-1,x.shape[-1]), x[:,1::2].reshape(-1,x.shape[-1])
    cc = c[:,None].expand(-1,x.shape[1]//2,-1).reshape_as(a)
    p = (world.utility(a,cc)-world.utility(b,cc)).sigmoid()
    generator = torch.Generator().manual_seed(seed)
    y = (torch.rand(p.shape,generator=generator)<p).float()
    return cc,a,b,y,p


class GeometryRefresh:
    """Use equal-weight teacher/current (or teacher/original) anchors.

    Teacher anchors stay fixed, isolating the change in the student half. Fresh
    noise uses a private RNG: refreshing never changes the adaptation batches.
    Both the metric and its complement projector update; no derivative is taken
    through sampling anchors, fitting the geometry, or the refresh history.
    """
    def __init__(self, reward, original, teacher_anchors, c, cfg, mode, every, initial, student_only=False):
        assert mode in ('refresh_original','refresh_current')
        self.reward, self.original = reward, original
        self.teacher_anchors, self.c, self.cfg = teacher_anchors, c, cfg
        self.mode, self.every, self.initial = mode, every, initial
        self.student_only = student_only
        self.history, self.latest = [], initial

    def __call__(self, step, model, geometry):
        if step == 0 or step % self.every:
            return geometry
        generator = torch.Generator().manual_seed(self.cfg['seed']+2601+step)
        shape = (len(self.c),self.cfg['anchors'],self.cfg['dim']) if self.student_only else self.teacher_anchors.shape
        noise = torch.randn(shape,generator=generator)
        source = model if self.mode == 'refresh_current' else self.original
        was_training = source.training
        source.eval()
        with torch.no_grad():
            current = draw_model(source,self.c,noise.shape[1],self.cfg,noise)
        source.train(was_training)
        anchors = current if self.student_only else torch.cat([self.teacher_anchors,current],dim=1)
        new = fit_geometry(self.reward,anchors,self.c,self.cfg['k'])
        initial_p = self.initial['U'] @ self.initial['U'].T
        old_p = geometry['U'] @ geometry['U'].T
        new_p = new['U'] @ new['U'].T
        self.history.append({'step':step,
            'H_relative_change_from_initial': ((new['H']-self.initial['H']).norm()/self.initial['H'].norm()).item(),
            'projector_change_from_initial': (new_p-initial_p).norm().item(),
            'projector_change_from_previous': (new_p-old_p).norm().item(),
            'H_trace': torch.trace(new['H']).item(),
            'geometry_sha256':tensor_hash([new[k] for k in ['U','H','Hc','root']])})
        self.latest = new
        return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='configs/adaptive.json')
    p.add_argument('--output',default='results/adaptive')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    source = Path(protocol['source_directory'])/f'seed{args.seed}'
    prior = json.loads((source/'protocol.json').read_text())
    cfg = dict(prior['base_config'],adapt_steps=protocol['adapt_steps'])
    if args.smoke:
        protocol.update(adapt_steps=4,refresh_every=2,eval_samples=32,eval_projections=32,quality_samples=8,
                        preference_pool_size=256,broad_contexts=128)
        for entry in protocol['reward_recipes'].values():
            entry.update(pairs=256,steps=4)
        cfg.update(adapt_steps=4,eval_pairs=128,log_every=2,adapt_log_every=2)
    out = Path(args.output)/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    # Serialize duplicate invocations of the same seed; distinct seeds may run
    # concurrently. Keep this descriptor alive until the function returns.
    run_lock = (out/'.run.lock').open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX)
    settings = {'protocol':protocol,'base_config':cfg,'smoke':args.smoke}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != settings:
        raise ValueError('Protocol changed; use a fresh output directory')
    save_json(out/'protocol.json',settings)
    if (out/'summary.json').exists():
        print('Already complete:',out)
        return
    torch.set_num_threads(cfg['threads'])
    log, started = Log(out),time.monotonic()
    world = World(cfg)
    generator_dir = Path(prior['protocol'].get('generator_sources',{}).get(str(args.seed),str(source/'generators')))

    def load_generator(kind,path):
        model = Denoiser(cfg['dim'],cfg[kind+'_hidden'],cfg[kind+'_depth'])
        model.load_state_dict(load_state(path,'cpu'))
        return freeze(model)

    teacher = load_generator('teacher',generator_dir/'checkpoints/teacher.pt')
    original = load_generator('student',generator_dir/'checkpoints/student.pt')
    frozen = {'teacher':fingerprint(teacher),'original':fingerprint(original)}
    pools, uniforms = preference_pool(world,cfg,protocol['preference_pool_size'])
    wider = broad_world(world,protocol['broad_contexts'],protocol['broad_item_noise'])
    broad_pools, broad_uniforms = preference_pool(wider,cfg,protocol['preference_pool_size'])
    # All fitting/checkpoint selection uses IDENTICAL catalog validation data.
    # Broader validation and test distributions are diagnostics only.
    broad_audit = {split:broad_pools[split] for split in ['val','test']}
    for split in ['val','test']:
        broad_pools[split], broad_uniforms[split] = pools[split],uniforms[split]
    save_json(out/'data.json',{
        'catalog_train_sha256':tensor_hash(pools['train'][:4]),
        'broad_train_sha256':tensor_hash(broad_pools['train'][:4]),
        'validation_sha256':tensor_hash(pools['val'][:4]),
        'nested_catalog_comparisons':True,
        'catalog_contexts':len(world.contexts['train']), 'broad_contexts':len(wider.contexts['train']),
        'catalog_item_noise':cfg['item_noise'],'broad_item_noise':protocol['broad_item_noise'],
        'note':'200k pool differs from the earlier 80k pool. This study refits its baseline; it is not an exact reproduction of the earlier reward.'})
    rewards, reward_rows = {},[]
    for name,recipe in protocol['reward_recipes'].items():
        tick = time.monotonic()
        local_cfg = dict(cfg,reward_hidden=recipe['hidden'],reward_steps=recipe['steps'])
        data, flips = (pools,uniforms) if recipe['pool']=='catalog' else (broad_pools,broad_uniforms)
        reward,metrics = train_reward(world,local_cfg,recipe,data,flips,out/'rewards'/name,log)
        rewards[name] = reward
        row = {'name':name,'recipe':recipe,'metrics':metrics,'training_seconds':time.monotonic()-tick,
               'reward_hash':fingerprint(reward),
               'catalog_test':quality(reward,pools['test']),
               'broad_test':quality(reward,broad_audit['test'])}
        reward_rows.append(row)
    # Training is complete before inspecting gradient audits or adapted test outputs.
    save_json(out/'reward_selection.json',{'criterion':protocol['selection'],
        'best_catalog_validation':min(reward_rows,key=lambda r:r['metrics']['validation_observed']['nll'])['name'],
        'adaptation_rewards':protocol['adapt_rewards'],'all_conditions_predeclared':True})
    torch.manual_seed(cfg['seed']+401)
    c = world.contexts['train']
    with torch.no_grad():
        bank = draw_model(teacher,c,cfg['teacher_bank'],cfg)
        ss = draw_model(original,c,cfg['anchors']//2,cfg)
    teacher_anchors = bank[:,:cfg['anchors']//2]
    anchors = torch.cat([teacher_anchors,ss],dim=1)
    geometries = {}
    for row in reward_rows:
        reward = rewards[row['name']]
        geometry,diag = geometry_diagnostics(world,reward,anchors,c,cfg['k'])
        geometries[row['name']] = geometry
        row['train_anchor_geometry'] = diag
    # Evaluation's learned-null metric is always in the INITIAL baseline subspace.
    # The primary metrics use held-out truth and do not depend on the refreshed U.
    evaluator = Evaluator(world,original,teacher,cfg,geometries['baseline']['U'],
                          protocol['eval_samples'],protocol['eval_projections'])
    audit_x = torch.cat([evaluator.original[:,:protocol['quality_samples']//2],
                         evaluator.teacher[:,:protocol['quality_samples']//2]],dim=1)
    for row in reward_rows:
        reward = rewards[row['name']]
        row['heldout_generator_gradients'] = gradient_quality(world,reward,audit_x,evaluator.c,cfg['k'])
        row['heldout_generator_pairs'] = quality(reward,generated_pairs(world,audit_x,evaluator.c,cfg['seed']+2701))
        save_json(out/'rewards'/row['name']/'audit.json',row)
        log('reward_audit',name=row['name'],nll=row['catalog_test']['nll'],
            cosine=row['heldout_generator_gradients']['gradient_cosine'],
            style_gradient_fraction=row['heldout_generator_gradients']['gradient_style_fraction'])
    rows = []
    for reward_name in protocol['adapt_rewards']:
        reward,initial = rewards[reward_name],geometries[reward_name]
        for mode in protocol['modes']:
            name = reward_name+'__'+mode
            directory = out/'conditions'/name
            (directory/'checkpoints').mkdir(parents=True,exist_ok=True)
            if (directory/'result.json').exists():
                rows.append(json.loads((directory/'result.json').read_text()))
                continue
            refresh = None if mode=='fixed' else GeometryRefresh(reward,original,teacher_anchors,c,cfg,
                                                               mode,protocol['refresh_every'],initial)
            method = {'name':name,'geometry':'preference','lambda':protocol['lambda']}
            tick = time.monotonic()
            # Restart an incomplete condition from its original initialization, not a
            # checkpoint with missing geometry history after an interrupted publication.
            path = directory/'checkpoints'/f'{name}.pt'
            if path.exists():
                path.unlink()
            model,trace = adapt(world,original,bank,initial,cfg,method,directory,log,refresh=refresh)
            elapsed = time.monotonic()-tick
            final_geometry = refresh.latest if refresh else initial
            checkpoint(directory/'geometry.pt',final_geometry)
            save_json(directory/'traces.json',{name:trace})
            with torch.no_grad():
                x = draw_model(model,evaluator.c,evaluator.n,cfg,evaluator.noise)
            metrics = evaluator.measure(x)
            final_audit = gradient_quality(world,reward,x[:,:protocol['quality_samples']],evaluator.c,cfg['k'])
            row = {'name':name,'reward':reward_name,'mode':mode,'seed':args.seed,
                   'metrics':metrics,'adaptation_seconds':elapsed,
                   'refresh_history':refresh.history if refresh else [],
                   'current_student_gradient_audit':final_audit,
                   'current_student_pair_audit':quality(reward,generated_pairs(world,x,evaluator.c,cfg['seed']+2702)),
                   'checkpoint':str(path),'final_geometry':str(directory/'geometry.pt')}
            assert fingerprint(reward)==next(r['reward_hash'] for r in reward_rows if r['name']==reward_name)
            save_json(directory/'result.json',row)
            rows.append(row)
            log('condition_complete',name=name,teacher_error=metrics['normalized_teacher_error'],
                preservation_error=metrics['normalized_preservation_error'],seconds=elapsed)
    assert frozen=={'teacher':fingerprint(teacher),'original':fingerprint(original)}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json',{'status':'complete','seed':args.seed,'rewards':reward_rows,'results':rows,
        'references':{name:evaluator.measure(x) for name,x in [('original',evaluator.original),
            ('teacher',evaluator.teacher),('original_fresh',evaluator.original_fresh),('teacher_fresh',evaluator.teacher_fresh)]},
        'frozen_model_hashes':frozen,'peak_rss_mib':peak,'wall_seconds':time.monotonic()-started})
    log('complete',peak_rss_mib=peak,seconds=time.monotonic()-started)


if __name__=='__main__':
    main()
