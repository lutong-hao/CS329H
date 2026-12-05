"""Post-hoc diagnostic: fresh teacher draws on seen versus unseen contexts.

No training or checkpoint selection. Checks the same fixed early/late endpoints.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from .world import World
from .models import Denoiser, freeze
from .run import load_state, draw_model, save_json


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
    def model(source,path):
        result=Denoiser(cfg['dim'],cfg[source+'_hidden'],cfg[source+'_depth'])
        result.load_state_dict(load_state(path,'cpu'))
        return freeze(result)
    teacher=model('teacher',generator_dir/'checkpoints/teacher.pt')
    original=model('student',generator_dir/'checkpoints/student.pt')
    names=['baseline','steps_1200','bilinear','bilinear_1200','oracle_400','oracle_1200']
    models={'original':original}
    for name in names:
        models[name]=model('student',run/f'conditions/{name}/checkpoints/{name}.pt')
    result=[]
    n=256
    with torch.no_grad():
        for index,split in enumerate(['train','test']):
            c=world.contexts[split]
            torch.manual_seed(cfg['seed']+901+index)
            noise=torch.randn(len(c),n,cfg['dim'])
            t=draw_model(teacher,c,n,cfg)
            t2=draw_model(teacher,c,n,cfg)
            target=world.utility(t,c[:,None,:])
            teacher_again=world.utility(t2,c[:,None,:])
            floor=(target.sort(-1).values-teacher_again.sort(-1).values).square().mean().item()
            for name,m in models.items():
                x=draw_model(m,c,n,cfg,noise)
                score=world.utility(x,c[:,None,:])
                mse_mean=(score.mean(-1)-target.mean(-1)).square().mean().item()
                w2=(score.sort(-1).values-target.sort(-1).values).square().mean().item()
                row={'seed':args.seed,'split':split,'condition':name,'samples_per_context':n,
                     'utility_w2_squared':w2,'context_mean_score_mse':mse_mean,
                     'teacher_sampling_w2_squared':floor,'true_utility':score.mean().item(),
                     'teacher_utility':target.mean().item(),
                     'content_distance_to_catalog':world.stats(x,c)['content_distance_to_catalog']}
                result.append(row)
    save_json(root/f'generalization/seed{args.seed}.json',{'rows':result,
              'note':'Fresh evaluation draws on seen and held-out contexts. Fixed checkpoints; no tuning.'})
    print(json.dumps({'seed':args.seed,'evaluated':len(result)}))


if __name__=='__main__':
    main()
