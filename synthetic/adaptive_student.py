"""Student-only expectation: fixed original anchors versus refreshed current ones.

This supplement reuses the broader-support reward from the main study. Its two
conditions share their initial geometry, with 128 student anchors and no teacher
anchors. The teacher target bank is retained for the unchanged OT objective.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import platform
import time

import torch

from .adaptive import GeometryRefresh, gradient_quality, generated_pairs, quality
from .benchmark import Evaluator
from .models import Denoiser, Reward, freeze
from .run import Log, adapt, checkpoint, draw_model, fingerprint, load_state, save_json
from .transport import fit_geometry
from .world import World


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',default='results/adaptive')
    parser.add_argument('--seed',required=True,type=int)
    args = parser.parse_args()
    root = Path(args.directory)
    source = root/f'seed{args.seed}'
    settings = json.loads((source/'protocol.json').read_text())
    cfg,protocol = settings['base_config'],settings['protocol']
    prior_source = Path(protocol['source_directory'])/f'seed{args.seed}'
    prior = json.loads((prior_source/'protocol.json').read_text())['protocol']
    generator_dir = Path(prior.get('generator_sources',{}).get(str(args.seed),str(prior_source/'generators')))
    out = root/'student_only'/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        print('Already complete:',out)
        return
    save_json(out/'protocol.json',{'source':str(source),'reward':'broader_support','geometry_distribution':'student only',
        'modes':['fixed','refresh_current'],'anchors':cfg['anchors'],'refresh_every':protocol['refresh_every'],
        'adapt_steps':cfg['adapt_steps'],'lambda':protocol['lambda']})
    log,start = Log(out),time.monotonic()
    torch.set_num_threads(cfg['threads'])
    world = World(cfg)
    def load_model(kind):
        model = Denoiser(cfg['dim'],cfg[kind+'_hidden'],cfg[kind+'_depth'])
        model.load_state_dict(load_state(generator_dir/f'checkpoints/{kind}.pt','cpu'))
        return freeze(model)
    teacher,original = load_model('teacher'),load_model('student')
    reward = Reward(cfg['dim'],protocol['reward_recipes']['broader_support']['hidden'])
    reward.load_state_dict(load_state(source/'rewards/broader_support/reward.pt','cpu'))
    freeze(reward)
    hashes = [fingerprint(model) for model in [teacher,original,reward]]
    torch.manual_seed(cfg['seed']+401)
    c = world.contexts['train']
    with torch.no_grad():
        bank = draw_model(teacher,c,cfg['teacher_bank'],cfg)
        anchors = draw_model(original,c,cfg['anchors'],cfg)
    geometry = fit_geometry(reward,anchors,c,cfg['k'])
    evaluator = Evaluator(world,original,teacher,cfg,geometry['U'],protocol['eval_samples'],protocol['eval_projections'])
    rows = []
    for mode in ['fixed','refresh_current']:
        name = 'student_only__'+mode
        directory = out/'conditions'/name
        (directory/'checkpoints').mkdir(parents=True,exist_ok=True)
        if (directory/'result.json').exists():
            rows.append(json.loads((directory/'result.json').read_text()))
            continue
        path = directory/'checkpoints'/f'{name}.pt'
        if path.exists():
            path.unlink()
        refresh = None if mode=='fixed' else GeometryRefresh(reward,original,bank[:,:cfg['anchors']//2],c,cfg,
            mode,protocol['refresh_every'],geometry,student_only=True)
        method = {'name':name,'geometry':'preference','lambda':protocol['lambda']}
        tick = time.monotonic()
        model,trace = adapt(world,original,bank,geometry,cfg,method,directory,log,refresh)
        elapsed = time.monotonic()-tick
        save_json(directory/'traces.json',{name:trace})
        checkpoint(directory/'geometry.pt',refresh.latest if refresh else geometry)
        with torch.no_grad():
            x = draw_model(model,evaluator.c,evaluator.n,cfg,evaluator.noise)
        row = {'name':name,'mode':mode,'seed':args.seed,'metrics':evaluator.measure(x),
            'refresh_history':refresh.history if refresh else [],'adaptation_seconds':elapsed,
            'current_student_gradient_audit':gradient_quality(world,reward,x[:,:protocol['quality_samples']],evaluator.c,cfg['k']),
            'current_student_pair_audit':quality(reward,generated_pairs(world,x,evaluator.c,cfg['seed']+2702))}
        rows.append(row)
        save_json(directory/'result.json',row)
        log('condition_complete',name=name,teacher_error=row['metrics']['normalized_teacher_error'],
            preservation_error=row['metrics']['normalized_preservation_error'])
    assert hashes==[fingerprint(model) for model in [teacher,original,reward]]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json',{'status':'complete','seed':args.seed,'results':rows,'frozen_hashes':hashes,
        'wall_seconds':time.monotonic()-start,'peak_rss_mib':peak})


if __name__=='__main__':
    main()
