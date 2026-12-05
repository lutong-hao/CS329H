"""Small controlled follow-ups, using the unchanged SPOT adaptation implementation."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import platform
import resource
import time

import torch
from torch import nn

from .models import Reward, BilinearReward, LowRankBilinearReward, freeze
from .world import World
from .transport import fit_geometry, reward_gradients
from .run import (Log, save_json, checkpoint, fingerprint, load_state, reward_stats,
                  fit_diffusion, draw_model, evaluate, adapt)


class OracleReward(nn.Module):
    """Diagnostic control ONLY. Not a learned reward or a proposed deployable method."""
    def __init__(self, a):
        super().__init__()
        self.register_buffer('a', a.detach().clone())

    def forward(self, x, c):
        return ((c @ self.a) * x).sum(-1)


class ScaledReward(nn.Module):
    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, x, c):
        return self.scale * self.model(x, c)


def flip_labels(data, uniform, probability):
    """Nested random flips; comparison features and clean BT probabilities stay shared."""
    c, a, b, y, p = data
    return c, a, b, torch.where(uniform < probability, 1-y, y), probability + (1-2*probability)*p


def preference_pool(world, cfg, count):
    pools, uniforms = {}, {}
    for index, split in enumerate(['train', 'val', 'test']):
        torch.manual_seed(cfg['seed'] + 710 + index)
        pools[split] = world.pairs(split, count if split == 'train' else cfg['eval_pairs'])
        gen = torch.Generator().manual_seed(cfg['seed'] + 713 + index)
        uniforms[split] = torch.rand(len(pools[split][0]), generator=gen)
    return pools, uniforms


def train_reward(world, cfg, recipe, pools, uniforms, directory, log):
    directory.mkdir(parents=True, exist_ok=True)
    if recipe['kind'] == 'oracle':
        model = freeze(OracleReward(world.A))
        return model, {'diagnostic_oracle': True, 'test_clean': reward_stats(model, pools['test']),
                       'parameter_count': 0, 'selected_step': 0}
    torch.manual_seed(cfg['seed'] + 721)
    if recipe['kind'] == 'bilinear':
        model = BilinearReward(cfg['dim'])
    elif recipe['kind'] == 'low_rank_bilinear':
        model = LowRankBilinearReward(cfg['dim'], recipe['rank'])
    else:
        model = Reward(cfg['dim'], cfg['reward_hidden'])
    path = directory/'reward.pt'
    if path.exists() and (directory/'metrics.json').exists():
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model), json.loads((directory/'metrics.json').read_text())
    q = recipe.get('label_flip', 0)
    train = tuple(t[:recipe['pairs']] for t in flip_labels(pools['train'], uniforms['train'], q))
    val = flip_labels(pools['val'], uniforms['val'], q)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['reward_lr'], weight_decay=1e-5)
    batch_rng = torch.Generator().manual_seed(cfg['seed'] + 722)
    jitter_rng = torch.Generator().manual_seed(cfg['seed'] + 723)
    best, best_state, selected = float('inf'), None, None
    history = []
    for step in range(cfg['reward_steps']):
        ix = torch.randint(len(train[0]), (cfg['pretrain_batch'],), generator=batch_rng)
        c, a, b, y = [v[ix] for v in train[:4]]
        jitter = recipe.get('input_jitter', 0)
        if jitter:
            a = a + jitter * torch.randn(a.shape, generator=jitter_rng)
            b = b + jitter * torch.randn(b.shape, generator=jitter_rng)
        loss = nn.functional.binary_cross_entropy_with_logits(model(a,c)-model(b,c), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        if (step+1) % cfg['log_every'] == 0 or step+1 == cfg['reward_steps']:
            stats = reward_stats(model, val)
            history.append({'step': step+1, 'validation_nll': stats['nll']})
            if stats['nll'] < best:
                best, best_state, selected = stats['nll'], copy.deepcopy(model.state_dict()), step+1
    model.load_state_dict(best_state)
    freeze(model)
    metrics = {'validation_observed': reward_stats(model, val),
               'validation_clean': reward_stats(model, pools['val']),
               'test_clean': reward_stats(model, pools['test']), 'selected_step': selected,
               'actual_train_flip_rate': (uniforms['train'][:recipe['pairs']] < q).float().mean().item(),
               'parameter_count': sum(p.numel() for p in model.parameters()), 'history': history}
    checkpoint(path, model.state_dict())
    save_json(directory/'metrics.json', metrics)
    log('reward_complete', recipe=directory.name, selected_step=selected,
        test_nll=metrics['test_clean']['nll'])
    return model, metrics


def geometry_diagnostics(world, reward, anchors, c, k):
    geo = fit_geometry(reward, anchors, c, k)
    g = reward_gradients(reward, anchors, c)
    true_g = (c @ world.A)[:, None, :].expand_as(g)
    overlap = (world.U.T @ geo['U']).square().sum()
    ev = torch.linalg.eigvalsh(geo['Hc'])
    metrics = {
        'subspace_recall': (overlap/world.cfg['rank']).item(),
        'subspace_precision': (overlap/k).item(),
        'gradient_cosine': nn.functional.cosine_similarity(g,true_g,dim=-1).mean().item(),
        'gradient_style_fraction': ((g@world.V).square().sum()/g.square().sum().clamp_min(1e-12)).item(),
        'H_trace': torch.trace(geo['H']).item(),
        'conditional_effective_rank': (ev.sum(-1).square()/ev.square().sum(-1).clamp_min(1e-12)).mean().item(),
        'learned_eigenvalues': geo['eigenvalues'],
    }
    return geo, metrics


def extra_metrics(world, x, original, c, base):
    difference = x-original
    content = (difference@world.U)@world.U.T
    w = c@world.A
    direction = w/w.norm(dim=-1,keepdim=True).clamp_min(1e-10)
    parallel = (content*direction[:,None,:]).sum(-1,keepdim=True)*direction[:,None,:]
    return {'content_tangent_drift': (content-parallel).square().sum(-1).mean().item(),
            'content_parallel_drift': parallel.square().sum(-1).mean().item(),
            'content_distance_increase': world.stats(x,c)['content_distance_to_catalog']-base['content_distance_to_catalog']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='configs/focused.json')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',default='results/focused')
    args = p.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    cfg = json.loads(Path(protocol['base_config']).read_text())
    cfg.update(protocol.get('base_overrides', {}))
    cfg.update(seed=args.seed, device='cpu')
    torch.set_num_threads(cfg['threads'])
    out = Path(args.output)/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    locked = {'protocol':protocol,'base_config':cfg}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != locked:
        raise ValueError('Output directory has a different protocol')
    save_json(out/'protocol.json',locked)
    if (out/'summary.json').exists():
        print('Already complete:',out)
        return
    log, start = Log(out), time.monotonic()
    world = World(cfg)
    generator_dir = Path(protocol.get('generator_sources',{}).get(str(args.seed), str(out/'generators')))
    (generator_dir/'checkpoints').mkdir(parents=True,exist_ok=True)
    # Reuse only generators trained on the same world, contexts and architecture.
    world_keys = ['seed','dim','rank','spectrum_power','catalog_size','style_radius','item_noise',
                  'student_style','teacher_style','beta_student','beta_teacher','train_contexts',
                  'val_contexts','test_contexts','pretrain_batch','pretrain_lr','teacher_hidden',
                  'teacher_depth','teacher_steps','student_hidden','student_depth','student_steps']
    if (generator_dir/'config.json').exists():
        prior = json.loads((generator_dir/'config.json').read_text())
        assert all(prior[k] == cfg[k] for k in world_keys), 'Generator cache config mismatch'
    else:
        save_json(generator_dir/'config.json',cfg)
    teacher = fit_diffusion(world,cfg,'teacher',generator_dir,log)
    original = fit_diffusion(world,cfg,'student',generator_dir,log)
    frozen = {'teacher':fingerprint(teacher),'original':fingerprint(original)}
    torch.manual_seed(cfg['seed']+402)
    with torch.no_grad():
        vc = world.contexts['val']
        vs, vt = [draw_model(m,vc,cfg['eval_samples'],cfg) for m in [original,teacher]]
        vs_stats, vt_stats = world.stats(vs,vc), world.stats(vt,vc)
    ready = vt_stats['true_utility'] > vs_stats['true_utility'] and max(
        vs_stats['style_distance_to_catalog'],vt_stats['style_distance_to_catalog']) <= protocol['max_validation_style_distance']
    save_json(out/'readiness.json',{'generators_ready':ready,'original':vs_stats,'teacher':vt_stats})
    if not ready and protocol.get('require_generator_ready',True):
        raise RuntimeError('Generator fidelity failed. Do not silently exclude this seed.')
    # Low-quality reward geometries are outcomes of this study, never an exclusion rule.
    torch.manual_seed(cfg['seed']+401)
    c = world.contexts['train']
    with torch.no_grad():
        bank = draw_model(teacher,c,cfg['teacher_bank'],cfg)
        ss = draw_model(original,c,cfg['anchors']//2,cfg)
    anchors = torch.cat([bank[:,:cfg['anchors']//2],ss],dim=1)
    tc = world.contexts['test']
    torch.manual_seed(cfg['seed']+601)
    noise = torch.randn(len(tc),cfg['eval_samples'],cfg['dim'])
    with torch.no_grad():
        original_samples = draw_model(original,tc,cfg['eval_samples'],cfg,noise)
        teacher_samples = draw_model(teacher,tc,cfg['eval_samples'],cfg)
    base = world.stats(original_samples,tc)
    tstats = world.stats(teacher_samples,tc)
    gap = tstats['true_utility']-base['true_utility']
    pools, uniforms = preference_pool(world,cfg,max(r['pairs'] for r in protocol['reward_recipes'].values()))
    rewards, geometries, rows = {}, {}, []
    for condition in protocol['conditions']:
        name, recipe_name = condition['name'], condition['reward']
        condition_out = out/'conditions'/name
        (condition_out/'checkpoints').mkdir(parents=True,exist_ok=True)
        if recipe_name not in rewards:
            rewards[recipe_name] = train_reward(world,cfg,protocol['reward_recipes'][recipe_name],
                                                pools,uniforms,out/'rewards'/recipe_name,log)
        reward, reward_stats_ = rewards[recipe_name]
        reward_hash = fingerprint(reward)
        scale, k = condition.get('reward_scale',1.0), condition.get('k',cfg['k'])
        cache_key = (recipe_name,scale,k)
        if cache_key not in geometries:
            geometries[cache_key] = geometry_diagnostics(world,ScaledReward(reward,scale),anchors,c,k)
        geometry, diagnostics = geometries[cache_key]
        if (condition_out/'result.json').exists():
            rows.append(json.loads((condition_out/'result.json').read_text()))
            continue
        run_cfg = dict(cfg, k=k, epsilon=condition.get('epsilon',cfg['epsilon']),
                       adapt_steps=condition.get('adapt_steps',cfg['adapt_steps']))
        method = {'name':name,'geometry':condition.get('geometry','preference'),'lambda':condition.get('lambda',0.1)}
        save_json(condition_out/'config.json',{'base':run_cfg,'condition':condition,'method':method})
        model, trace = adapt(world,original,bank,geometry,run_cfg,method,condition_out,log)
        metrics, xs = evaluate(world,model,original_samples,teacher_samples,tc,noise,run_cfg,geometry['U'])
        metrics['teacher_gap_closed'] = (metrics['true_utility']-base['true_utility'])/gap if gap>1e-8 else None
        metrics.update(extra_metrics(world,xs,original_samples,tc,base))
        row = {'seed':args.seed,'name':name,'condition':condition,'metrics':metrics,
               'geometry':diagnostics,'reward':reward_stats_, 'original':base,'teacher':tstats,
               'diagnostic_oracle':recipe_name=='oracle', 'reward_hash':reward_hash}
        assert reward_hash == fingerprint(reward), 'Frozen reward changed'
        save_json(condition_out/'traces.json',{name:trace})
        save_json(condition_out/'result.json',row)
        rows.append(row)
        log('condition_complete',name=name,gap_closed=metrics['teacher_gap_closed'],
            style_tv=metrics['style_tv_from_original'],content_change=metrics['content_distance_increase'])
        del model,xs
    assert frozen == {'teacher':fingerprint(teacher),'original':fingerprint(original)}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json',{'status':'complete','seed':args.seed,'results':rows,
              'wall_seconds':time.monotonic()-start,'peak_process_memory_mib':peak,'frozen_hashes':frozen,
              'environment':{'python':platform.python_version(),'torch':torch.__version__}})
    log('complete',conditions=len(rows),wall_seconds=time.monotonic()-start,peak_process_memory_mib=peak)


if __name__ == '__main__':
    main()
