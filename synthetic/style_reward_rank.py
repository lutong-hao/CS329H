"""Matched, resumable style-count, reward-corruption and true-rank experiments.

No ground-truth geometry enters a learned-reward condition. Oracle/noisy reward
conditions are diagnostics; every test metric uses the unchanged clean world.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
from statistics import mean, stdev
import time

import torch

from .adaptive import broad_world, gradient_quality
from .additional_baselines import BaselineSeed
from .benchmark import Evaluator, tensor_hash
from .efficiency import ValidationEvaluator, budget_anchors
from .focused import OracleReward, preference_pool, train_reward
from .highdim import MemoryBoundWorld, generator_readiness
from .models import Denoiser, Reward, diffusion_loss, freeze
from .overnight import Seed, path_name
from .overnight_inputs import models as legacy_models
from .run import checkpoint, draw_model, fingerprint, load_state, reward_stats, save_json
from .transport import Transport, fit_geometry


def worlds(plan, base):
    return list(dict.fromkeys([(len(base['student_style']), base['rank'])] +
        [(n, base['rank']) for n in plan['style_counts']] +
        [(len(base['student_style']), r) for r in plan['true_ranks']]))


def world_config(base, seed, styles, rank):
    cfg = dict(base, seed=seed, rank=rank, k=rank)
    if styles != len(base['student_style']):
        cfg.update(student_style=[.8] + [.2/(styles-1)]*(styles-1),
                   teacher_style=[1/styles]*styles)
    return cfg


def corrupted_matrix(a, sigma, seed):
    """Fixed orthogonal perturbation; preserve expected squared gradient norm."""
    if sigma < 0 or not math.isfinite(sigma):
        raise ValueError('Noise must be finite and nonnegative')
    if sigma == 0:
        return a.clone()
    ad = a.double()
    b = torch.randn(ad.shape, generator=torch.Generator().manual_seed(seed + 6801), dtype=ad.dtype)
    b -= (b*ad).sum()/ad.square().sum()*ad
    b *= ad.norm()/b.norm()
    return ((ad+sigma*b)/math.sqrt(1+sigma*sigma)).to(a.dtype)


class Pause(RuntimeError):
    pass


class Limits:
    def __init__(self, out, hours, minimum_free_gib):
        self.out, self.hours, self.free = out, hours, minimum_free_gib
        self.path = out/'runtime.json'
        self.previous = json.loads(self.path.read_text())['elapsed_seconds'] if self.path.exists() else 0.
        self.start = time.monotonic()
        self.last = 0.
        self.signal = None
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

    def stop(self, number, frame):
        self.signal = number

    def save(self):
        elapsed = self.previous + time.monotonic()-self.start
        save_json(self.path, dict(elapsed_seconds=elapsed, maximum_hours=self.hours))
        return elapsed

    def check(self):
        now = time.monotonic()
        if now-self.last < 5 and self.signal is None:
            return
        self.last = now
        elapsed = self.save()
        if self.signal is not None:
            raise Pause(f'received signal {self.signal}')
        if elapsed >= self.hours*3600:
            raise Pause('cumulative runtime limit reached')
        if shutil.disk_usage(self.out).free < self.free*1024**3:
            raise Pause('disk reserve reached')


def fit_generator(world, cfg, kind, out, limits):
    folder = out/'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    final, rolling = folder/f'{kind}.pt', folder/f'{kind}-resume.pt'
    torch.manual_seed(cfg['seed'] + (201 if kind == 'teacher' else 301))
    model = Denoiser(cfg['dim'], cfg[kind+'_hidden'], cfg[kind+'_depth'])
    if final.exists():
        model.load_state_dict(load_state(final, 'cpu'))
        return freeze(model)
    ema = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['pretrain_lr'])
    previous = 0
    if rolling.exists():
        state = load_state(rolling, 'cpu')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        previous = state['step']
    step = previous
    def save():
        checkpoint(rolling, dict(step=step, model=model.state_dict(), ema=ema.state_dict(),
                                optimizer=opt.state_dict(), rng=torch.get_rng_state()))
    try:
        for step in range(previous+1, cfg[kind+'_steps']+1):
            # Check before an update; step records only updates actually performed.
            step -= 1
            limits.check()
            contexts = world.contexts['train']
            c = contexts[torch.randint(len(contexts), (cfg['pretrain_batch'],))]
            loss = diffusion_loss(model, world.sample(c, kind).squeeze(1), c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError('nonfinite generator update')
            opt.step()
            with torch.no_grad():
                for p, ep in zip(model.parameters(), ema.parameters()):
                    ep.lerp_(p, 1-min(.995, (step+1)/(step+10)))
            step += 1
            if step % 1000 == 0:
                save()
                print(json.dumps(dict(phase=kind, step=step, seed=cfg['seed'], loss=loss.item())), flush=True)
    except Pause:
        save()
        raise
    checkpoint(final, ema.state_dict())
    if rolling.exists():
        rolling.unlink()
    return freeze(ema)


def learned_reward(world, cfg, plan, out, limits):
    directory = out/'reward'
    directory.mkdir(exist_ok=True)
    final = directory/'reward.pt'
    if final.exists() and (directory/'metrics.json').exists():
        model = Reward(cfg['dim'], cfg['reward_hidden'])
        model.load_state_dict(load_state(final, 'cpu'))
        return freeze(model)
    catalog, _ = preference_pool(world, cfg, 1)
    broad = broad_world(world, plan['reward_contexts'], plan['reward_item_noise'])
    pools, uniforms = preference_pool(broad, cfg, plan['preference_pairs'])
    pools['val'], pools['test'] = catalog['val'], catalog['test']
    save_json(directory/'data.json', dict(training_pairs_sha256=tensor_hash(pools['train'][:4]),
              validation_sha256=tensor_hash(pools['val'][:4])))
    def log(phase, **details):
        print(json.dumps(dict(phase=phase, **details)), flush=True)
        limits.check()
    model, initial = train_reward(world, cfg, dict(kind='mlp', pairs=plan['preference_pairs']),
                                  pools, uniforms, directory/'initial', log)
    model.requires_grad_(True)
    average = freeze(copy.deepcopy(model))
    opt = torch.optim.Adam(model.parameters(), lr=plan['reward_refine_lr'], weight_decay=1e-5)
    gen = torch.Generator().manual_seed(cfg['seed']+722)
    n, batch = len(pools['train'][0]), (cfg['pretrain_batch'],)
    for _ in range(initial['selected_step']):
        torch.randint(n, batch, generator=gen)
    best = reward_stats(model, pools['val'])['nll']
    best_state, selected = copy.deepcopy(model.state_dict()), 0
    history = [dict(step=0, validation_nll=best)]
    for step in range(1, plan['reward_refine_steps']+1):
        limits.check()
        ix = torch.randint(n, batch, generator=gen)
        c, a, b, y = [v[ix] for v in pools['train'][:4]]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a,c)-model(b,c), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        with torch.no_grad():
            for avg, p in zip(average.parameters(), model.parameters()):
                avg.lerp_(p, 1-plan['reward_ema_decay'])
        if step % 400 == 0 or step == plan['reward_refine_steps']:
            nll = reward_stats(average, pools['val'])['nll']
            history.append(dict(step=step, validation_nll=nll))
            if nll < best:
                best, selected, best_state = nll, step, copy.deepcopy(average.state_dict())
    model.load_state_dict(best_state)
    checkpoint(final, best_state)
    save_json(directory/'metrics.json', dict(initial=initial, refinement=history,
              selected_extra_updates=selected, test_clean=reward_stats(model, pools['test'])))
    return freeze(model)


class ExperimentSeed:
    def __init__(self, world, teacher, original, reward, cfg, plan, out, reuse_data=None):
        self.seed, self.cfg, self.world = cfg['seed'], cfg, world
        self.original, self.reward = original, reward
        self.plan, self.transport = plan, Transport(cfg['epsilon'])
        path = out/'references.pt'
        if path.exists():
            data = load_state(path, 'cpu')
        elif reuse_data is not None:
            data = {key:reuse_data[key] for key in ['bank','val_noise','val_original','val_teacher','test']}
            data['anchors'] = None
        else:
            def draw(model, c, n, salt):
                noise = torch.randn(len(c), n, cfg['dim'], generator=torch.Generator().manual_seed(self.seed+salt))
                with torch.no_grad():
                    return noise, draw_model(model, c, n, cfg, noise)
            c, vc = world.contexts['train'], world.contexts['val']
            _, bank = draw(teacher, c, cfg['teacher_bank'], 3101)
            _, ss = draw(original, c, cfg['anchors']//2, 3102)
            vn, vo = draw(original, vc, plan['validation_samples'], 3104)
            _, vt = draw(teacher, vc, plan['validation_samples'], 3103)
            ev = Evaluator(world, original, teacher, cfg, world.U, cfg['eval_samples'], plan['eval_projections'])
            data = dict(bank=bank, anchors=budget_anchors(bank, ss), val_noise=vn, val_original=vo, val_teacher=vt,
                        test={key:getattr(ev,key) for key in ['noise','original','teacher','teacher_fresh','original_fresh']})
        if data.get('anchors') is None:
            c = world.contexts['train']
            noise = torch.randn(len(c), cfg['anchors']//2, cfg['dim'], generator=torch.Generator().manual_seed(self.seed+3102))
            with torch.no_grad():
                data['anchors'] = budget_anchors(data['bank'], draw_model(original,c,cfg['anchors']//2,cfg,noise))
        if not path.exists():
            checkpoint(path, data)
        self.data, self.teacher = data, teacher

    def condition(self, reward, folder):
        self.reward = reward
        if hasattr(self, '_isotropic'):
            del self._isotropic
        path = folder/'geometry.pt'
        if path.exists():
            geo = load_state(path, 'cpu')
        else:
            geo = fit_geometry(reward, self.data['anchors'], self.world.contexts['train'], self.cfg['k'])
            checkpoint(path, geo)
            audit = gradient_quality(self.world, reward, self.data['val_original'][:,:16],
                                     self.world.contexts['val'], self.cfg['k'])
            save_json(folder/'geometry.json', dict(audit=audit, eigenvalues=geo['eigenvalues'],
                      reward_sha256=fingerprint(reward), mean_trace=geo['Hc'].diagonal(dim1=-2,dim2=-1).sum(-1).mean().item()))
        self.data['geometry'] = geo
        self.test = Evaluator(self.world,self.original,self.teacher,self.cfg,geo['U'],
                              self.cfg['eval_samples'],self.plan['eval_projections'], reference_bank=self.data['test'])
        self.val = ValidationEvaluator(self.world.contexts['val'],self.data['val_original'],self.data['val_teacher'],
                 self.data['val_noise'],self.cfg,geo['U'],self.plan['eval_projections'],reward)

    def loss(self, model, spec):
        return (Seed.loss if spec['method']=='preference' else BaselineSeed.loss)(self, model, spec)


def trajectory(s, spec, out, limits):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'metrics.json').exists():
        return json.loads((out/'metrics.json').read_text())
    torch.manual_seed(s.seed+501)
    model = copy.deepcopy(s.original).requires_grad_(True).train()
    opt = torch.optim.Adam(model.parameters(), lr=spec['lr'])
    previous, seconds, history = 0, 0., []
    rolling = out/'resume.pt'
    if rolling.exists():
        state = load_state(rolling, 'cpu')
        assert state['spec'] == spec
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        previous, seconds, history = state['step'], state['train_seconds'], state['history']
    step = previous
    started = time.monotonic()
    def save():
        checkpoint(rolling, dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                   spec=spec, step=step, train_seconds=seconds+time.monotonic()-started, history=history))
    try:
        for step in range(previous+1, s.plan['adapt_steps']+1):
            step -= 1
            limits.check()
            loss, parts = s.loss(model,spec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError(f'nonfinite adaptation at update {step+1}')
            opt.step()
            step += 1
            history.append([step,loss.item(),float(norm),*parts])
            if step % s.plan['checkpoint_every'] == 0:
                save()
    except Pause:
        save()
        raise
    seconds += time.monotonic()-started
    checkpoint(out/'model.pt', model.state_dict())
    with torch.no_grad():
        val = draw_model(model,s.val.c,s.data['val_noise'].shape[1],s.cfg,s.data['val_noise'])
        vm = s.val.measure(val)
        vm['learned_utility'] = s.reward(val,s.val.c[:,None].expand_as(val)).mean().item()
        save_json(out/'validation.json', vm)
        test = draw_model(model,s.test.c,s.test.n,s.cfg,s.test.noise)
        tm = s.test.measure(test)
        if s.plan['save_outputs']:
            checkpoint(out/'outputs.pt',dict(test=test,validation=val))
    row = dict(seed=s.seed, spec=spec, step=step, validation=vm, test=tm, train_seconds=seconds)
    save_json(out/'trace.json',history)
    save_json(out/'metrics.json',row)
    if rolling.exists():
        rolling.unlink()
    return row


def summarize(out, plan):
    rows = []
    for path in sorted(out.glob('styles*_rank*/seed*/conditions/*/runs/*/metrics.json')):
        row = json.loads(path.read_text())
        parts = path.relative_to(out).parts
        row.update(world=parts[0],condition=parts[3])
        rows.append(row)
    save_json(out/'metrics.json',rows)
    groups = {}
    for row in rows:
        key = row['world'],row['condition'],row['spec']['method'],row['spec']['lambda']
        groups.setdefault(key,[]).append(row)
    averages = []
    for (world,condition,method,lam), values in sorted(groups.items()):
        item = dict(world=world,condition=condition,method=method,penalty=lam,n=len(values),
                    complete=set(v['seed'] for v in values)==set(plan['seeds']))
        for metric in ['teacher_gap_closed','normalized_preservation_error','normalized_teacher_error','true_utility','style_tv_from_original']:
            v = [row['test'][metric] for row in values]
            item[metric],item[metric+'_sd'] = mean(v),stdev(v) if len(v)>1 else None
        averages.append(item)
    save_json(out/'means.json',averages)
    # Selections read only validation values; test rows are attached afterwards.
    selected = []
    keys = sorted(set((r['world'],r['condition'],r['spec']['method'],r['seed']) for r in rows))
    for world,condition,method,seed in keys:
        candidates = [r for r in rows if (r['world'],r['condition'],r['spec']['method'],r['seed'])==(world,condition,method,seed)]
        if len(candidates) != len(plan['lambdas']):
            continue
        for cap in plan['validation_style_caps']:
            allowed = [r for r in candidates if r['validation']['preservation_error']<=cap]
            chosen = max(allowed,key=lambda r:(r['validation']['learned_utility'],-r['spec']['lambda'])) if allowed else None
            selected.append(dict(world=world,condition=condition,method=method,seed=seed,cap=cap,feasible=bool(allowed),selected=chosen))
    save_json(out/'validation-selected.json',selected)
    return rows


def main(args):
    plan = json.loads(args.config.read_text())
    base_protocol = json.loads(Path(plan['base_config_file']).read_text())
    base = base_protocol['base_config']
    if args.smoke:
        plan.update(seeds=[0],style_counts=[3,8],true_ranks=[2,8],noise_levels=[0,.5],lambdas=[0,.1],
                    adapt_steps=2,checkpoint_every=1,validation_samples=8,eval_projections=8,preference_pairs=32,
                    reward_contexts=8,reward_hidden=16,reward_steps=2,reward_refine_steps=2,minimum_free_gib=.1)
        base.update(train_contexts=8,val_contexts=4,test_contexts=4,eval_pairs=16,catalog_size=16,
                    teacher_hidden=16,student_hidden=16,teacher_steps=2,student_steps=2,pretrain_batch=8,
                    sample_steps=2,anchors=8,teacher_bank=8,eval_samples=8,log_every=2,threads=2)
    base.update(reward_hidden=plan['reward_hidden'],reward_steps=plan['reward_steps'])
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('synthetic').glob('*.py'))}
    protocol = dict(plan=plan,base_config=base,smoke=args.smoke,source_sha256=source,
                    legacy_root=str(args.legacy_root) if args.legacy_root else None)
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != protocol:
        raise ValueError('Protocol/source changed; use a fresh output directory')
    save_json(out/'protocol.json',protocol)
    nworlds = len(worlds(plan,base))
    total = (nworlds+len(plan['noise_levels']))*len(plan['seeds'])*len(plan['methods'])*len(plan['lambdas'])
    save_json(out/'design.json',dict(worlds=worlds(plan,base),trajectories=total,updates_each=plan['adapt_steps']))
    if args.plan_only:
        print(json.dumps(dict(total=total,worlds=worlds(plan,base))))
        return
    torch.set_num_threads(base['threads'])
    limits = Limits(out,args.max_hours,plan['minimum_free_gib'])
    progress = dict(status='running',total=total,completed=0)
    try:
        for styles, rank in worlds(plan,base):
            for seed in plan['seeds']:
                limits.check()
                cfg = world_config(base,seed,styles,rank)
                directory = out/f'styles{styles}_rank{rank}'/f'seed{seed}'
                directory.mkdir(parents=True,exist_ok=True)
                progress.update(world=directory.parent.name,seed=seed,phase='preparing')
                save_json(out/'status.json',progress)
                save_json(directory/'config.json',cfg)
                world = MemoryBoundWorld(cfg)
                baseline = styles==len(base['student_style']) and rank==base['rank']
                legacy = None
                if args.legacy_root and baseline and not args.smoke:
                    legacy = load_state(args.legacy_root/'frozen'/f'seed{seed}.pt','cpu')
                    # World state is checked against the original frozen experiment.
                    for key in ['A','content','styles']:
                        torch.testing.assert_close(getattr(world,key),legacy['world'][key],rtol=0,atol=0)
                    for split in world.contexts:
                        torch.testing.assert_close(world.contexts[split],legacy['world']['contexts'][split],rtol=0,atol=0)
                    teacher,original,reward = legacy_models(args.legacy_root,seed,cfg)
                    for key,model in [('teacher',teacher),('student',original),('reward',reward)]:
                        assert fingerprint(model)==legacy['inputs'][key+'_sha256']
                else:
                    teacher = fit_generator(world,cfg,'teacher',directory,limits)
                    original = fit_generator(world,cfg,'student',directory,limits)
                    reward = learned_reward(world,cfg,plan,directory,limits)
                save_json(directory/'inputs.json',dict(teacher=fingerprint(teacher),student=fingerprint(original),
                          reward=fingerprint(reward),legacy_reused=legacy is not None))
                if not (directory/'readiness.json').exists():
                    save_json(directory/'readiness.json',generator_readiness(world,{'teacher':teacher,'student':original},cfg,base_protocol))
                s = ExperimentSeed(world,teacher,original,reward,cfg,plan,directory,legacy)
                conditions = [('learned',reward)]
                if baseline:
                    conditions += [(f'oracle_noise{sigma:g}',freeze(OracleReward(corrupted_matrix(world.A,sigma,seed)))) for sigma in plan['noise_levels']]
                for condition,rm in conditions:
                    folder = directory/'conditions'/condition
                    folder.mkdir(parents=True,exist_ok=True)
                    s.condition(rm,folder)
                    for lam in plan['lambdas']:
                        for method in plan['methods']:
                            limits.check()
                            spec = dict(method=method,lr=plan['adapt_lr'],**{'lambda':lam})
                            progress.update(phase='adaptation',condition=condition,spec=spec)
                            save_json(out/'status.json',progress)
                            trajectory(s,spec,folder/'runs'/path_name(spec),limits)
                            progress['completed'] += 1
                            save_json(out/'status.json',progress)
                            print(json.dumps(progress),flush=True)
                    summarize(out,plan)
        rows = summarize(out,plan)
        assert len(rows)==total
        save_json(out/'status.json',dict(status='finished',completed=len(rows),total=total))
    except Pause as error:
        rows = summarize(out,plan)
        save_json(out/'status.json',dict(progress,status='paused',completed=len(rows),reason=str(error)))
        raise SystemExit(75)
    except Exception as error:
        save_json(out/'status.json',dict(progress,status='failed',error=repr(error)))
        raise
    finally:
        limits.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/style_reward_rank64.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy-root',type=Path)
    parser.add_argument('--max-hours',type=float,default=72)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--plan-only',action='store_true')
    main(parser.parse_args())
