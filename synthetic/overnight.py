"""Resumable four-seed campaign. All committed cutoffs contain the full replay state."""
import argparse
import copy
import fcntl
import itertools
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .benchmark import Evaluator, tensor_hash
from .dpo import draw_corruption, preference_logits
from .efficiency import ValidationEvaluator
from .highdim import MemoryBoundWorld
from .models import diffusion_loss
from .overnight_inputs import models
from .overnight_report import summarize
from .reward_architecture import read
from .run import draw_model, fingerprint, ot_batch_loss, save_json
from .transport import Transport


def log(phase, **values):
    print(json.dumps(dict(time=time.time(), phase=phase, **values)), flush=True)


class Seed:
    def __init__(self, root, seed):
        self.seed = seed
        self.data = d = torch.load(root / 'frozen' / f'seed{seed}.pt', map_location='cpu')
        self.cfg = cfg = d['cfg']
        torch.set_num_threads(cfg['threads'])
        self.world = MemoryBoundWorld(cfg)
        vars(self.world).update(d['world'])
        teacher, self.original, self.reward = models(root, seed, cfg)
        for k, m in [('student',self.original), ('reward',self.reward), ('teacher',teacher)]:
            assert fingerprint(m) == d['inputs'][k+'_sha256']
        assert tensor_hash([d['bank']]) == d['inputs']['teacher_bank_sha256']
        previous = read(root / 'paired' / f'seed{seed}.json')
        assert d['inputs'] == previous['ot_inputs']
        for key in ['observed_train_sha256','validation_sha256']:
            assert d[key] == previous[key]
        assert tensor_hash(d['pairs']) == d['observed_train_sha256']
        assert tensor_hash(d['val_pairs']) == d['validation_sha256']
        self.test = Evaluator(self.world,self.original,teacher,cfg,d['geometry']['U'],
                              cfg['eval_samples'],128,reference_bank=d['test'])
        self.val = ValidationEvaluator(self.world.contexts['val'],d['val_original'],d['val_teacher'],
                                      d['val_noise'],cfg,d['geometry']['U'],128,self.reward)
        self.transport = Transport(cfg['epsilon'])

    @torch.no_grad()
    def save_measurements(self, directory, test, val, extra):
        val_metrics = self.val.measure(val)
        contexts = self.val.c[:,None].expand_as(val)
        val_metrics['learned_utility'] = self.reward(val,contexts).mean().item()
        test_metrics = self.test.measure(test)
        torch.save({'validation': val, 'test': test}, directory / 'outputs.pt')
        save_json(directory / 'metrics.json', dict(validation=val_metrics, test=test_metrics, **extra))

    def loss(self, model, spec):
        family = spec['method']
        ctx = self.world.contexts['train']
        if family in ('preference','euclidean'):
            loss, align, reg = ot_batch_loss(model,self.original,ctx,self.data['bank'],self.data['geometry'],
                                            self.cfg,{'geometry':family,'lambda':spec['lambda']},self.transport)
            return loss, [align.item(),reg.item()]
        if family == 'dpo':
            ids = torch.randint(len(self.data['pairs'][3]),(64,))
            c,a,b,y = [v[ids] for v in self.data['pairs']]
            t,noise = draw_corruption(len(ids),64,torch.default_generator,1000)
            logits,_,_ = preference_logits(model,self.original,c,a,b,t,noise,spec['beta'])
            return F.binary_cross_entropy_with_logits(logits,y), []
        assert family == 'sft'
        ids = torch.randint(len(ctx),(self.cfg['prompts_per_step'],))
        pick = torch.randint(self.data['bank'].shape[1],(len(ids),self.cfg['samples_per_prompt']))
        targets = self.data['bank'][ids[:,None],pick]
        return diffusion_loss(model,targets.flatten(0,1),ctx[ids,None].expand_as(targets).reshape(-1,64)), []


def path_name(spec):
    family = spec['method']
    if family == 'routing':
        return f"routing_p{spec['probability']:g}"
    name = f"{family}_lr{spec['lr']:g}"
    for k in ('lambda','beta'):
        if k in spec:
            name += f"_{k}{spec[k]:g}"
    return name


def commit(directory, writer):
    # A directory is visible to readers only after every file has been closed and synced.
    tmp = directory.with_name('.'+directory.name+'.partial')
    tmp.mkdir(parents=True,exist_ok=True)
    writer(tmp)
    for p in tmp.iterdir():
        with p.open('rb') as f:
            os.fsync(f.fileno())
    os.rename(tmp,directory)
    fd = os.open(directory.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def routing(s, spec, dest):
    if (dest/'step0').exists():
        return
    def write(tmp):
        result = {}
        masks = {}
        for split, original, teacher, salt in [('test',s.test.original,s.test.teacher,8103),
                ('validation',s.data['val_original'],s.data['val_teacher'],8104)]:
            g = torch.Generator().manual_seed(s.seed + salt)
            mask = torch.rand(original.shape[:2],generator=g) < spec['probability']
            result[split] = torch.where(mask.unsqueeze(-1),teacher,original)
            masks[split] = mask
        torch.save(masks,tmp/'routing-masks.pt')
        s.save_measurements(tmp,result['test'],result['validation'],dict(seed=s.seed,step=0,spec=spec,train_seconds=0.))
    commit(dest/'step0',write)


def train_to(s, spec, markers, dest):
    if (dest/f'step{markers[-1]}').is_dir():
        return
    seed_offset = {'dpo':1801, 'sft':9201}.get(spec['method'],501)
    torch.manual_seed(s.seed + seed_offset)
    model = copy.deepcopy(s.original).requires_grad_(True).train()
    opt = torch.optim.Adam(model.parameters(),lr=spec['lr'])
    previous = max((step for step in markers if (dest/f'step{step}').is_dir()),default=0)
    seconds = 0.
    if previous:
        state = torch.load(dest/f'step{previous}'/'state.pt',map_location='cpu')
        assert (state['seed'],state['spec'],state['step']) == (s.seed,spec,previous)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        seconds = state['train_seconds']
    history = []
    started = time.monotonic()
    for step in range(previous+1,markers[-1]+1):
        loss,parts = s.loss(model,spec)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError(f'nonfinite training at {step}')
        opt.step()
        history.append([step,loss.item(),float(norm),*parts])
        if step not in markers:
            continue
        seconds += time.monotonic()-started
        rng = torch.get_rng_state()
        def write(tmp):
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng,
                            seed=s.seed,spec=spec,step=step,train_seconds=seconds),tmp/'state.pt')
            save_json(tmp/'trace.json',history)
            with torch.no_grad():
                test = draw_model(model,s.test.c,s.test.n,s.cfg,s.test.noise)
                val = draw_model(model,s.val.c,s.data['val_noise'].shape[1],s.cfg,s.data['val_noise'])
            s.save_measurements(tmp,test,val,dict(step=step,seed=s.seed,spec=spec,train_seconds=seconds))
        commit(dest/f'step{step}',write)
        torch.set_rng_state(rng)
        log('checkpoint',seed=s.seed,condition=dest.name,step=step,train_seconds=round(seconds,2))
        history = []
        started = time.monotonic()


def schedule(plan):
    # Wide coverage first. Every later wave resumes exactly from its own earlier checkpoint.
    for i in range(4):
        if i==0:
            for p in plan['routing_probabilities']:
                yield i,dict(method='routing',probability=p),[0]
        for lr in plan['sft_learning_rates']:
            steps=[v for v in plan['sft_steps'] if v <= [400,1200,1600,3200][i]]
            yield i,dict(method='sft',lr=lr),steps
        for beta,lr in itertools.product(plan['dpo_betas'],plan['dpo_learning_rates']):
            steps=[v for v in plan['dpo_steps'] if v <= [400,4000,8000,12000][i]]
            yield i,dict(method='dpo',beta=beta,lr=lr),steps
        for lam,lr,method in itertools.product(plan['ot_penalties'],plan['ot_learning_rates'],('preference','euclidean')):
            steps=[v for v in plan['ot_steps'] if v <= [400,1200,1600,3200][i]]
            if i >= 2:
                if lr != 0.0001:
                    continue
                steps += plan['ot_central_extensions']
            if i == 3:
                if lam not in plan['ot_long_penalties']:
                    continue
                steps += plan['ot_long_steps']
            yield i,{'method':method,'lambda':lam,'lr':lr},steps


def main(root):
    root = root.resolve()
    plan = read(root/'configs/overnight64.json')
    out = root/'results'
    out.mkdir(exist_ok=True)
    with (out/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'protocol.json').exists():
            assert read(out/'protocol.json') == plan
        save_json(out/'protocol.json',plan)
        seeds = {n:Seed(root,n) for n in plan['seeds']}
        failed = []
        active_wave = 0
        for wave,spec,markers in schedule(plan):
            if wave != active_wave:
                summarize(out,plan,f"through wave {active_wave + 1}")
                active_wave = wave
            for n,s in seeds.items():
                dest = out/f'seed{n}'/path_name(spec)
                dest.mkdir(parents=True,exist_ok=True)
                if (dest/'failed.json').exists():
                    if str(dest) not in failed:
                        failed.append(str(dest))
                    continue
                details=dict(wave=wave,seed=n,spec=spec,through=markers[-1])
                save_json(out/'status.json',dict(status='running',**details))
                try:
                    if spec['method']=='routing':
                        routing(s,spec,dest)
                    else:
                        train_to(s,spec,markers,dest)
                except FloatingPointError as e:
                    save_json(dest/'failed.json',dict(reason=str(e),**details))
                    failed.append(str(dest))
                    log('numerical_failure',reason=str(e),**details)
        summarize(out,plan,'finished')
        save_json(out/'status.json',dict(status='finished',numerical_failures=failed))
        log('finished',numerical_failures=failed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
