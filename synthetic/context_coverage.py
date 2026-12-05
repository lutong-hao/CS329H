"""Post-hoc context-coverage experiment, keeping pretrained models/reward fixed."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import platform
import time

import torch
from .world import World
from .models import Reward, Denoiser, freeze
from .focused import OracleReward, geometry_diagnostics, extra_metrics
from .run import load_state, draw_model, save_json, adapt, evaluate, fingerprint, Log


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--directory',default='results/focused')
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    root=Path(args.directory)
    run=root/f'seed{args.seed}'
    locked=json.loads((run/'protocol.json').read_text())
    cfg,protocol=locked['base_config'],locked['protocol']
    torch.set_num_threads(cfg['threads'])
    world=World(cfg)
    generator_dir=Path(protocol.get('generator_sources',{}).get(str(args.seed),str(run/'generators')))
    def load_generator(source):
        m=Denoiser(cfg['dim'],cfg[source+'_hidden'],cfg[source+'_depth'])
        m.load_state_dict(load_state(generator_dir/f'checkpoints/{source}.pt','cpu'))
        return freeze(m)
    teacher,original=load_generator('teacher'),load_generator('student')
    reward=Reward(cfg['dim'],cfg['reward_hidden'])
    reward.load_state_dict(load_state(run/'rewards/baseline/reward.pt','cpu'))
    freeze(reward)
    out=root/'context_coverage'/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    config={'source_config':cfg,'adaptation_contexts':256,'adapt_steps':1200,
            'lambda':0.1,'new_context_seed':cfg['seed']+1001,
            'intervention':'Append 192 fresh contexts; no generator or reward retraining.'}
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config
    save_json(out/'config.json',config)
    if (out/'summary.json').exists():
        print('Already complete:',out);return
    log,start=Log(out),time.monotonic()
    frozen={n:fingerprint(m) for n,m in [('teacher',teacher),('original',original),('reward',reward)]}
    gen=torch.Generator().manual_seed(cfg['seed']+1001)
    extra=torch.randn(256-len(world.contexts['train']),cfg['dim'],generator=gen)
    world.contexts['train']=torch.cat([world.contexts['train'],extra])
    assert all(not torch.any(torch.all(extra[:,None,:]==world.contexts[s][None,:,:],dim=-1)) for s in ['val','test'])
    c=world.contexts['train']
    torch.manual_seed(cfg['seed']+401)
    with torch.no_grad():
        bank=draw_model(teacher,c,cfg['teacher_bank'],cfg)
        ss=draw_model(original,c,cfg['anchors']//2,cfg)
    anchors=torch.cat([bank[:,:cfg['anchors']//2],ss],dim=1)
    tc=world.contexts['test']
    torch.manual_seed(cfg['seed']+601)
    noise=torch.randn(len(tc),cfg['eval_samples'],cfg['dim'])
    with torch.no_grad():
        xs=draw_model(original,tc,cfg['eval_samples'],cfg,noise)
        xt=draw_model(teacher,tc,cfg['eval_samples'],cfg)
    base,tstats=world.stats(xs,tc),world.stats(xt,tc)
    rows=[]
    for name,head in [('mlp_256',reward),('oracle_256',freeze(OracleReward(world.A)))]:
        dest=out/name
        (dest/'checkpoints').mkdir(parents=True,exist_ok=True)
        geo,diag=geometry_diagnostics(world,head,anchors,c,cfg['k'])
        run_cfg=dict(cfg,train_contexts=256,adapt_steps=1200)
        method={'name':name,'geometry':'preference','lambda':0.1}
        model,trace=adapt(world,original,bank,geo,run_cfg,method,dest,log)
        metrics,adapted=evaluate(world,model,xs,xt,tc,noise,run_cfg,geo['U'])
        metrics['teacher_gap_closed']=(metrics['true_utility']-base['true_utility'])/(tstats['true_utility']-base['true_utility'])
        metrics.update(extra_metrics(world,adapted,xs,tc,base))
        row={'seed':args.seed,'name':name,'metrics':metrics,'geometry':diag,'original':base,'teacher':tstats}
        save_json(dest/'result.json',row)
        save_json(dest/'traces.json',{name:trace})
        rows.append(row)
        log('condition_complete',name=name,gap=metrics['teacher_gap_closed'],w2=metrics['utility_w2_squared'])
    assert frozen=={n:fingerprint(m) for n,m in [('teacher',teacher),('original',original),('reward',reward)]}
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json',{'results':rows,'wall_seconds':time.monotonic()-start,'peak_process_memory_mib':peak,
                                'frozen_hashes':frozen,'status':'complete'})
    log('complete',seconds=time.monotonic()-start,peak_mib=peak)


if __name__=='__main__':
    main()
