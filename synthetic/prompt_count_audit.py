"""Number of distinct contexts for estimating the uncentered reward-gradient second moment."""
import json
from pathlib import Path
from statistics import mean
import torch
import numpy as np
from .models import Denoiser, Reward, freeze
from .run import draw_model, fingerprint, load_state, save_json
from .transport import reward_gradients

ROOT = Path(__file__).resolve().parents[1]/'results/geometry_followup'
COUNTS = [64, 128, 256, 512, 1024, 2048]
def audit(seed):
    src = ROOT/'anchor_inputs'/f'seed{seed}'
    cfg = json.loads((src/'protocol.json').read_text())['base_config']
    d, k = cfg['dim'], cfg['rank']
    assert (d,k)==(64,8) and cfg['spectrum_power']==0
    archive = np.load(ROOT/'anchor_inputs/worlds.npz')
    utrue, train, trueg = (torch.from_numpy(archive[f'{key}{seed}']) for key in ('u','c','g'))
    # The true A is used only to score the estimator, never to fit it.
    A = (utrue@utrue.T) / k**0.5
    torch.testing.assert_close(train@A, trueg, atol=1e-6, rtol=1e-5)
    ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(8540+seed))
    def gaussian(n, offset):
        return torch.randn(n,d,generator=torch.Generator().manual_seed(offset+seed))
    c=torch.cat((train[ids],gaussian(1536,18020)))
    test=gaussian(128,18030)
    hashes=json.loads((ROOT.parent/'cloud_64d_download'/f'seed{seed}'/'summary.json').read_text())['frozen_hashes']
    r=Reward(d,cfg['reward_hidden'])
    r.load_state_dict(load_state(src/'reward/reward.pt','cpu'));freeze(r)
    assert fingerprint(r)==hashes['reward']
    models=[]
    for kind in ['teacher','student']:
        m=Denoiser(d,cfg[kind+'_hidden'],cfg[kind+'_depth'])
        m.load_state_dict(load_state(src/'checkpoints'/f'{kind}.pt','cpu'));freeze(m)
        assert fingerprint(m)==hashes['teacher' if kind=='teacher' else 'original']
        models.append(m)
    def grads(contexts, offset, historical_noise=False):
        out=[]
        for j,m in enumerate(models):
            gen=torch.Generator().manual_seed(offset+2*seed+j)
            # Generate 256 noise vectors but evaluate only the first 16, to reproduce
            # exactly the 64-prompt subset used in the earlier output-count audit.
            chunk=[]
            for batch in contexts.split(64):
                z=torch.randn(len(batch),256 if historical_noise else 16,d,generator=gen)[:,:16].contiguous()
                with torch.no_grad(): x=draw_model(m,batch,16,cfg,z)
                chunk.append(reward_gradients(r,x,batch))
            out.append(torch.cat(chunk))
        return torch.cat(out,dim=1)
    samples=grads(c,9340,True); eval_grad=grads(test,18140)
    g=test@A; oracle=g.unsqueeze(2)*g.unsqueeze(1)
    rows=[]
    def measure(pool,n,design):
        a=pool[:n].flatten(0,1); h=a.T@a/len(a)
        u=torch.linalg.eigh(h)[1][:,-k:]; b=eval_grad@u
        bh=b.transpose(1,2)@b/b.shape[1]
        error=(u@bh@u.T-oracle).norm()/oracle.norm()
        return dict(seed=seed,prompts=n,design=design,
                overlap=((utrue.T@u).square().sum()/k).item(),
                irrelevant_energy=(1-(utrue.T@h@utrue).trace()/h.trace()).item(),
                heldout_conditional_relative_error=error.item())
    for n in COUNTS:rows.append(measure(samples,n,'original_then_fresh'))
    for n in COUNTS[:-1]:rows.append(measure(samples[512:],n,'fresh_only'))
    old=json.loads((ROOT/'anchor_count_audit.json').read_text())
    ref=next(v for v in old['rows'] if v['seed']==seed and v.get('per_source')==16)
    assert abs(rows[0]['overlap']-ref['overlap'])<1e-4 and abs(rows[0]['irrelevant_energy']-ref['irrelevant_energy'])<1e-4
    print('seed',seed,[(v['prompts'],round(v['overlap'],4),round(v['heldout_conditional_relative_error'],4)) for v in rows[:6]],flush=True)
    return rows

if __name__=='__main__':
    torch.set_num_threads(2); rows=[]
    for seed in range(3):
        rows+=audit(seed)
        save_json(ROOT/'prompt_count_audit.json',dict(rows=rows,outputs_per_source=16,eval_prompts_per_seed=128,complete=seed==2))
    for design in ('original_then_fresh','fresh_only'):
        for n in sorted({v['prompts'] for v in rows if v['design']==design}):
            rr=[v for v in rows if v['design']==design and v['prompts']==n]
            print(design,n,{key:round(mean(v[key] for v in rr),5) for key in ['overlap','irrelevant_energy','heldout_conditional_relative_error']})
