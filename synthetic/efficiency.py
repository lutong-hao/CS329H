"""Teacher-query and update efficiency, conditional on the same strong reward.

Finite, declared factorial design; validation-only penalty selection. Training
uses the existing adaptation implementation, with a checkpoint callback only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import platform
import resource
import time

import torch

from .benchmark import Evaluator, tensor_hash
from .closeness import directions, sorted_projections
from .models import Denoiser, Reward, freeze
from .run import Log, adapt, checkpoint, draw_model, fingerprint, load_state, save_json
from .transport import fit_geometry
from .world import World


def budget_anchors(teacher_bank, original_anchors):
    """Equal mixture mass with no additional teacher queries.

    Small banks are repeated deterministically, not enlarged with new samples.
    For the declared power-of-four budgets repetition gives uniform weights.
    """
    half = original_anchors.shape[1]
    n = min(half,teacher_bank.shape[1])
    assert half % n == 0, 'Anchor count must be divisible by the small teacher budget'
    teacher = teacher_bank[:,:n].repeat(1,half//n,1)
    return torch.cat([teacher,original_anchors],dim=1)


def quantile_projections(x,basis,n):
    """Exact equal-weight empirical quantile replication for nested sample counts."""
    assert n % x.shape[1] == 0
    return sorted_projections(x,basis).repeat_interleave(n//x.shape[1],dim=1)


class ValidationEvaluator:
    """No access to World, A, true U/V, utility or preference labels.

    Only the learned subspace and budgeted validation teacher outputs enter
    model selection. Full-feature projections in the learned complement measure
    preservation independently of the scalar learned reward values.
    """
    def __init__(self,c,original,teacher,noise,cfg,u,projections,reward=None):
        self.c,self.original,self.noise,self.cfg = c,original,noise,cfg
        self.u = u
        self.v = torch.linalg.qr(u,mode='complete').Q[:,u.shape[1]:]
        self.dp = directions(u.shape[1],projections)
        self.dn = directions(self.v.shape[1],projections)
        n = noise.shape[1]
        self.teacher_projection = quantile_projections(teacher@u,self.dp,n)
        self.original_projection = sorted_projections(original@u,self.dp)
        self.original_null = sorted_projections(original@self.v,self.dn)
        teacher_null = quantile_projections(teacher@self.v,self.dn,n)
        self.content_denominator = (self.original_projection-self.teacher_projection).square().mean().clamp_min(1e-12)
        self.null_denominator = (self.original_null-teacher_null).square().mean().clamp_min(1e-12)
        self.reward = reward
        if reward is not None:
            with torch.no_grad():
                self.teacher_scores = reward(teacher,c[:,None].expand_as(teacher)).sort(dim=1).values.repeat_interleave(n//teacher.shape[1],dim=1)
                original_scores = reward(original,c[:,None].expand_as(original)).sort(dim=1).values
                self.utility_denominator = (original_scores-self.teacher_scores).square().mean().clamp_min(1e-12)

    @torch.no_grad()
    def measure(self,x):
        content = (sorted_projections(x@self.u,self.dp)-self.teacher_projection).square().mean()
        null = (sorted_projections(x@self.v,self.dn)-self.original_null).square().mean()
        result = {'teacher_error':(content/self.content_denominator).item(),
                  'preservation_error':(null/self.null_denominator).item()}
        if self.reward is not None:
            scores = self.reward(x,self.c[:,None].expand_as(x)).sort(dim=1).values
            result['utility_error'] = ((scores-self.teacher_scores).square().mean()/self.utility_denominator).item()
        return result

    @torch.no_grad()
    def model(self,model):
        return self.measure(draw_model(model,self.c,self.noise.shape[1],self.cfg,self.noise))


def select_penalty(rows,cap,objective='teacher_error'):
    eligible = [row for row in rows if row['validation']['preservation_error']<=cap]
    if eligible:
        chosen = min(eligible,key=lambda row:(row['validation'][objective],row['lambda']))
    else:
        chosen = min(rows,key=lambda row:(row['validation']['preservation_error'],row['validation'][objective],row['lambda']))
    return chosen,bool(eligible)


def fit_trajectory(world,original,bank,geometry,cfg,family,penalty,steps,directory,log):
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'checkpoints').mkdir(exist_ok=True)
    if (directory/'trajectory.json').exists():
        return json.loads((directory/'trajectory.json').read_text())
    name = f'{family}_l{penalty:g}'
    final = directory/'checkpoints'/f'{name}.pt'
    if final.exists():
        # A stage without published metadata is incomplete; restart deterministically.
        final.unlink()
    endpoints = []
    started = time.monotonic()
    def on_step(step,model):
        if step not in steps:
            return
        path = final if step==max(steps) else directory/'checkpoints'/f'{name}_s{step}.pt'
        if step!=max(steps):
            checkpoint(path,model.state_dict())
        endpoints.append({'step':step,'checkpoint':str(path),'adaptation_seconds':time.monotonic()-started})
    method = {'name':name,'geometry':family,'lambda':penalty}
    _,trace = adapt(world,original,bank,geometry,dict(cfg,adapt_steps=max(steps)),method,directory,log,on_step=on_step)
    result = {'name':name,'family':family,'lambda':penalty,'endpoints':endpoints,
              'seconds':time.monotonic()-started}
    save_json(directory/'traces.json',{name:trace})
    save_json(directory/'trajectory.json',result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/efficiency.json')
    parser.add_argument('--output',default='results/efficiency')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    reward_source = Path(protocol['reward_source'])/f'seed{args.seed}'
    reward_settings = json.loads((reward_source/'protocol.json').read_text())
    prior_source = Path(reward_settings['protocol']['source_directory'])/f'seed{args.seed}'
    prior = json.loads((prior_source/'protocol.json').read_text())
    cfg = dict(prior['base_config'])
    if args.smoke:
        protocol.update(teacher_samples_per_context=[4,16],steps=[2,4],penalty_weights=[.1,1.],
                        validation_samples=32,eval_samples=32,eval_projections=32)
        cfg.update(adapt_log_every=4)
    out = Path(args.output)/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    run_lock = (out/'.run.lock').open('a')
    fcntl.flock(run_lock,fcntl.LOCK_EX)
    settings = {'protocol':protocol,'base_config':cfg,'smoke':args.smoke}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=settings:
        raise ValueError('Protocol changed; use a fresh output directory')
    save_json(out/'protocol.json',settings)
    if (out/'summary.json').exists():
        print('Already complete:',out)
        return
    torch.set_num_threads(cfg['threads'])
    log,started = Log(out),time.monotonic()
    world = World(cfg)
    generator_dir = Path(prior['protocol'].get('generator_sources',{}).get(str(args.seed),str(prior_source/'generators')))
    def load_model(kind,path):
        model = Denoiser(cfg['dim'],cfg[kind+'_hidden'],cfg[kind+'_depth'])
        model.load_state_dict(load_state(path,'cpu'))
        return freeze(model)
    original = load_model('student',generator_dir/'checkpoints/student.pt')
    teacher = load_model('teacher',generator_dir/'checkpoints/teacher.pt')
    recipe = reward_settings['protocol']['reward_recipes'][protocol['reward_name']]
    reward = Reward(cfg['dim'],recipe['hidden'])
    reward.load_state_dict(load_state(reward_source/'rewards'/protocol['reward_name']/'reward.pt','cpu'))
    freeze(reward)
    frozen = {name:fingerprint(model) for name,model in [('original',original),('teacher',teacher),('reward',reward)]}
    c,vc = world.contexts['train'],world.contexts['val']
    maximum = max(protocol['teacher_samples_per_context'])
    def noise(contexts,n,offset):
        return torch.randn(len(contexts),n,cfg['dim'],generator=torch.Generator().manual_seed(cfg['seed']+offset))
    with torch.no_grad():
        # Generate a maximal bank once for the study; each condition can access only
        # its nested prefix. Its information budget is the prefix size, never 256.
        bank = draw_model(teacher,c,maximum,cfg,noise(c,maximum,3101))
        original_anchors = draw_model(original,c,cfg['anchors']//2,cfg,noise(c,cfg['anchors']//2,3102))
        val_teacher = draw_model(teacher,vc,maximum,cfg,noise(vc,maximum,3103))
        val_noise = noise(vc,protocol['validation_samples'],3104)
        val_original = draw_model(original,vc,protocol['validation_samples'],cfg,val_noise)
    save_json(out/'data.json',{'max_training_bank_sha256':tensor_hash([bank]),
        'max_validation_bank_sha256':tensor_hash([val_teacher]),'reward_hash':frozen['reward'],
        'preference_comparisons_upfront':recipe['pairs'],
        'train_contexts':len(c),'validation_contexts':len(vc),'test_contexts':len(world.contexts['test']),
        'budgets':[{'per_context':n,'training_teacher_outputs':len(c)*n,
                    'validation_teacher_outputs':len(vc)*n,'total_teacher_outputs':(len(c)+len(vc))*n}
                   for n in protocol['teacher_samples_per_context']]})
    rows,choices,geometries = [],[],{}
    for n in protocol['teacher_samples_per_context']:
        local_bank = bank[:,:n].clone()
        anchors = budget_anchors(local_bank,original_anchors)
        geometry = fit_geometry(reward,anchors,c,cfg['k'])
        geometries[n] = geometry
        directory = out/f'teacher_{n}'
        directory.mkdir(exist_ok=True)
        checkpoint(directory/'geometry.pt',geometry)
        geometry_hash = tensor_hash([geometry[key] for key in ['U','H','Hc','root']])
        validator = ValidationEvaluator(vc,val_original,val_teacher[:,:n].clone(),val_noise,cfg,
                                        geometry['U'],protocol['eval_projections'],reward)
        for family in protocol['families']:
            for penalty in protocol['penalty_weights']:
                name = f'{family}_l{penalty:g}'
                run = fit_trajectory(world,original,local_bank,geometry,cfg,family,penalty,protocol['steps'],directory/name,log)
                for endpoint in run['endpoints']:
                    model = load_model('student',endpoint['checkpoint'])
                    rows.append({'seed':args.seed,'teacher_samples':n,'teacher_outputs':(len(c)+len(vc))*n,
                        'family':family,'lambda':penalty,**endpoint,'validation':validator.model(model)})
            for step in protocol['steps']:
                candidates = [row for row in rows if row['teacher_samples']==n and row['family']==family and row['step']==step]
                for cap in protocol['preservation_caps']:
                    for objective in protocol['selection_objectives']:
                        key = 'teacher_error' if objective=='content' else 'utility_error'
                        chosen,feasible = select_penalty(candidates,cap,key)
                        choices.append({'seed':args.seed,'teacher_samples':n,'family':family,'step':step,
                                        'objective':objective,'preservation_cap':cap,'lambda':chosen['lambda'],
                                        'validation_feasible':feasible,'validation':chosen['validation']})
        assert geometry_hash==tensor_hash([geometry[key] for key in ['U','H','Hc','root']])
        log('budget_fitted',teacher_samples=n,teacher_outputs=(len(c)+len(vc))*n)
    # Lock all penalty choices before accessing test generator outputs/true factors.
    save_json(out/'selection.json',{'criterion':protocol['selection'],'choices':choices})
    save_json(out/'validation.json',rows)
    evaluator = Evaluator(world,original,teacher,cfg,geometries[maximum]['U'],
                          protocol['eval_samples'],protocol['eval_projections'])
    original_metrics = evaluator.measure(evaluator.original)
    for row in rows:
        model = load_model('student',row['checkpoint'])
        row['metrics'] = evaluator.model(model)
        row['metrics']['normalized_utility_error'] = row['metrics']['utility_w2_squared']/original_metrics['utility_w2_squared']
        row['student_outputs_during_optimization'] = row['step']*cfg['prompts_per_step']*cfg['samples_per_prompt']
        row['selected_for'] = [{key:entry[key] for key in ['objective','preservation_cap']} for entry in choices
            if all(entry[k]==row[k] for k in ['teacher_samples','family','step','lambda'])]
    assert frozen=={name:fingerprint(model) for name,model in [('original',original),('teacher',teacher),('reward',reward)]}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json',{'status':'complete','seed':args.seed,'results':rows,'choices':choices,
        'references':{name:evaluator.measure(x) for name,x in [('original',evaluator.original),
             ('teacher',evaluator.teacher),('original_fresh',evaluator.original_fresh),('teacher_fresh',evaluator.teacher_fresh)]},
        'frozen_hashes':frozen,'peak_rss_mib':peak,'wall_seconds':time.monotonic()-started})
    log('complete',endpoints=len(rows),peak_rss_mib=peak,seconds=time.monotonic()-started)


if __name__=='__main__':
    main()
