"""Diagnostic only: how sampling changes estimated geometry for a frozen 64D reward."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch

from .models import Denoiser, Reward, freeze
from .transport import reward_gradients
from .run import draw_model, load_state, save_json, fingerprint

def score(U, Hc, H, true_u, g):
    # Equivalent ambient quadratic form for the preference cost, before division by k.
    fit = U @ Hc @ U.T
    target = g.unsqueeze(2)*g.unsqueeze(1)
    return dict(overlap=((U.T@true_u).square().sum()/U.shape[1]).item(),
                irrelevant_energy=(1-(true_u.T@H@true_u).trace()/H.trace()).item(),
                conditional_relative_error=((fit-target).norm()/target.norm()).item())

def main():
    root=Path('results/geometry_followup'); src=root/'anchor_inputs'
    worlds=np.load(src/'worlds.npz'); torch.set_num_threads(2)
    rows=[]
    for i in range(3):
        d=src/f'seed{i}'; cfg=json.loads((d/'protocol.json').read_text())['base_config']
        tu,c,g=[torch.tensor(worlds[f'{k}{i}']) for k in ('u','c','g')]
        for n in (16,256):
            geo=load_state(d/f'teacher_{n}/geometry.pt','cpu')
            rows.append(dict(seed=i,design='saved_512_prompts',budget=n,**score(geo['U'],geo['Hc'],geo['H'],tu,g)))
        # One fixed random subset per world; nested independent draws, same source weights.
        ids=torch.randperm(len(c),generator=torch.Generator().manual_seed(8540+i))[:64]
        c,g=c[ids],g[ids]
        hashes=json.loads(Path(f'results/cloud_64d_download/seed{i}/summary.json').read_text())['frozen_hashes']
        reward=Reward(cfg['dim'],cfg['reward_hidden'])
        reward.load_state_dict(load_state(d/'reward/reward.pt','cpu'));freeze(reward)
        assert hashes['reward']==fingerprint(reward)
        grads=[]
        for j,kind in enumerate(['teacher','student']):
            m=Denoiser(cfg['dim'],cfg[kind+'_hidden'],cfg[kind+'_depth'])
            m.load_state_dict(load_state(d/'checkpoints'/f'{kind}.pt','cpu'));freeze(m)
            assert hashes['teacher' if j==0 else 'original']==fingerprint(m)
            z=torch.randn(len(c),256,cfg['dim'],generator=torch.Generator().manual_seed(9340+2*i+j))
            with torch.no_grad(): x=draw_model(m,c,256,cfg,z)
            grads.append(reward_gradients(reward,x,c))
        for n in (4,16,64,256):
            a=torch.cat([v[:,:n] for v in grads],dim=1)
            h=a.flatten(0,1).T@a.flatten(0,1)/(a.shape[0]*a.shape[1])
            u=torch.linalg.eigh(h)[1][:,-cfg['k']:]
            b=a@u; hc=b.transpose(1,2)@b/b.shape[1]
            rows.append(dict(seed=i,design='nested_64_prompts',per_source=n,**score(u,hc,h,tu,g)))
        save_json(root/'anchor_count_audit.json',{'rows':rows})
        print('Finished diagnostic seed',i,flush=True)
    for design,key in [('saved_512_prompts','budget'),('nested_64_prompts','per_source')]:
        for n in sorted({r[key] for r in rows if r['design']==design}):
            rr=[r for r in rows if r['design']==design and r[key]==n]
            print(design,n,{k:round(mean(r[k] for r in rr),5) for k in ['overlap','irrelevant_energy','conditional_relative_error']})
if __name__=='__main__':main()
