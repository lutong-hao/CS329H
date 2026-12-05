"""Direct held-out oracle check for the frozen local 8D and cloud 64D neural rewards."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from torch.nn import functional as F

from .world import World
from .models import Denoiser, Reward, freeze
from .run import draw_model, fingerprint, load_state, save_json
from .transport import reward_gradients

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
def one(dim,seed):
    sr=f'seed{seed}'
    if dim==8:
        root=RES/'efficiency'/sr
        cfg=json.loads((root/'protocol.json').read_text())['base_config']
        focused=RES/'focused'/sr
        recipe=json.loads((focused/'protocol.json').read_text())['protocol']
        models=ROOT/recipe.get('generator_sources',{}).get(str(seed),str(focused/'generators'))
        reward_dir=RES/'adaptive'/sr/'rewards/broader_support'
        width=json.loads((reward_dir/'audit.json').read_text())['recipe']['hidden']
        u=World(cfg).U
    else:
        root=RES/'cloud_64d_download'/sr
        models=RES/'geometry_followup/anchor_inputs'/sr
        cfg=json.loads((models/'protocol.json').read_text())['base_config']
        reward_dir=models/'reward'; width=cfg['reward_hidden']
        with np.load(RES/'geometry_followup/anchor_inputs/worlds.npz') as ar:
            u=torch.from_numpy(ar[f'u{seed}'])
    assert cfg['spectrum_power']==0 and cfg['dim']==dim
    hashes=json.loads((root/'summary.json').read_text())['frozen_hashes']
    model=Reward(dim,width); model.load_state_dict(load_state(reward_dir/'reward.pt','cpu')); freeze(model)
    assert fingerprint(model)==hashes['reward']
    rng=lambda offset: torch.Generator().manual_seed(60120+seed*100+offset)
    c=torch.randn(256,dim,generator=rng(0))
    truth=((c@u)@u.T)/(cfg['rank']**.5)
    gs=[]
    for j,kind in enumerate(['teacher','student']):
        den=Denoiser(dim,cfg[kind+'_hidden'],cfg[kind+'_depth'])
        den.load_state_dict(load_state(models/'checkpoints'/f'{kind}.pt','cpu'));freeze(den)
        assert fingerprint(den)==hashes['teacher' if j==0 else 'original']
        z=torch.randn(len(c),16,dim,generator=rng(1+j))
        with torch.no_grad(): x=draw_model(den,c,16,cfg,z)
        gs.append(reward_gradients(model,x,c))
    g=torch.cat(gs,dim=1).double(); t=truth[:,None].double().expand_as(g); u=u.double()
    cosine=F.cosine_similarity(g,t,dim=-1)
    perp=g-(g@u)@u.T
    err=(g-t).square().sum()
    return dict(dim=dim,seed=seed,rank=cfg['rank'],cosine=cosine.mean().item(),
                mean_angle_degrees=cosine.clamp(-1,1).acos().rad2deg().mean().item(),
                relative_rmse=(err/t.square().sum()).sqrt().item(),
                irrelevant_energy_fraction=(perp.square().sum()/g.square().sum()).item(),
                fraction_error_energy_irrelevant=(perp.square().sum()/err).item())

if __name__=='__main__':
    torch.set_num_threads(2); rows=[]
    for seed in range(3):
        for dim in [8,64]:
            r=one(dim,seed); rows.append(r); print(r,flush=True)
    avgs={dim:{k:mean(r[k] for r in rows if r['dim']==dim) for k in rows[0] if k not in ('dim','seed','rank')} for dim in [8,64]}
    save_json(RES/'geometry_followup/dimension_gradient_audit.json',dict(prompts_per_seed=256,output_samples_per_source=16,rows=rows,means=avgs))
    print(avgs)
