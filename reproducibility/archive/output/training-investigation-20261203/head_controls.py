"""Real cached PickScore embeddings, not generated-image or LoRA experiments."""
import sys,json,math
from pathlib import Path
import numpy as np
import torch
from geomloss import SamplesLoss
from investigate import HERE,summary,ci

torch.set_num_threads(2)
sys.path.insert(0,str(HERE/'geometry-branch/analysis/pickscore_geometry'))
from common import load,complete_prompts,tangent_grad,second_moment,eig_desc

def main():
    e=load();groups=complete_prompts(e);gids=np.array(sorted(groups))
    np.random.default_rng(329).shuffle(gids);fit,test=gids[:22],gids[22:]
    fit_ids=np.concatenate([np.r_[groups[g]['sdxl'],groups[g]['sd15']] for g in fit])
    grads=torch.cat([tangent_grad(e.T,e.t_comp[fit_ids],e.v_comp[fit_ids]),
                     tangent_grad(e.T,e.t_val,e.va),tangent_grad(e.T,e.t_val,e.vb)])
    eig,u=eig_desc(second_moment(grads));u=u[:,:64]
    solver=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=.8,debias=True,backend='tensorized')
    rows=[]
    for gid in test:
        group=groups[gid];t=e.t_comp[group['sdxl'][0]]
        y=e.v_comp[group['sdxl']];x0=e.v_comp[group['sd15']]
        anchors=torch.cat([y,x0]);g=tangent_grad(e.T,t.expand(len(anchors),-1),anchors)
        hc=second_moment(g@u);ev,vec=torch.linalg.eigh(hc);root=(vec*ev.clamp_min(0).sqrt())@vec.T
        reward=lambda x:e.T*(torch.nn.functional.normalize(x,dim=-1)*t).sum(-1).mean()
        transport=lambda x:solver((x@u@root)*math.sqrt(2/64),(y@u@root)*math.sqrt(2/64))
        x=x0.clone().requires_grad_(True)
        tr=transport(x);tg=torch.autograd.grad(tr,x)[0]
        rw=reward(x);rg=torch.autograd.grad(rw,x)[0]
        initial_reward=float(rw);initial_ot=float(tr)
        directional=float((-tg*rg).sum());cos=float(torch.nn.functional.cosine_similarity(-tg.flatten(),rg.flatten(),dim=0))
        # Parameterize movement entirely in U; preservation outside U is zero by construction.
        a=torch.nn.Parameter(torch.zeros(4,64,dtype=torch.float64))
        opt=torch.optim.LBFGS([a],lr=1,max_iter=50,line_search_fn='strong_wolfe',tolerance_grad=1e-9)
        def closure():
            opt.zero_grad();v=transport(x0+a@u.T);v.backward();return v
        opt.step(closure)
        after=x0+a.detach()@u.T;delta=after-x0;outside=delta-(delta@u)@u.T
        # Reference is eight existing anchors; bootstrap stability says nothing about
        # unseen support or the global training H and is labeled accordingly.
        rng=np.random.default_rng(int(gid)+329)
        full_dir=vec[:,-1];stability={}
        for count in [2,4,8,64,128]:
            align=[];top=[]
            for rep in range(32):
                idx=rng.choice(8,count,replace=True);h=second_moment(g[idx]@u)
                ee,vv=torch.linalg.eigh(h);align.append(float((vv[:,-1]@full_dir).square()))
                top.append(float(ee[-1]/ee.sum()))
            stability[str(count)]=dict(mean_squared_top_direction_cosine=float(np.mean(align)),mean_top_fraction=float(np.mean(top)))
        rows.append(dict(prompt_id=int(gid),initial_score=initial_reward,teacher_score=float(reward(y)),
                         optimized_score=float(reward(after)),gain=float(reward(after))-initial_reward,
                         initial_ot=initial_ot,optimized_ot=float(transport(after)),
                         preservation=float(outside.square().sum(-1).mean()),
                         reward_descent_dot=directional,cosine_ot_descent_reward_gradient=cos,
                         feature_displacement_rms=float(delta.square().sum(-1).mean().sqrt()),
                         local_top_eigenvalue_fraction=float(ev[-1]/ev.sum()),anchor_bootstrap=stability))
        print('head control',len(rows),'/',len(test),flush=True)
    result=dict(scope='23 held-out prompts with four real cached SDXL and SD1.5 embeddings each. Post-projection 1024-d space; different data/coordinates from production 1280-d features. Optimized feature vectors need not correspond to images.',
        fitting='U64 fitted on the other 22 comparison prompts plus 318 separate cached validation pairs; no test-comparison prompts enter U.',
        anchor_bootstrap_caveat='Resampling only eight observed anchors; 64/128 draws are repeated observations, not 64/128 independent images.',
        train_retained_energy=float(eig[:64].sum()/eig.sum()),prompts=len(rows),
        reward_descent_positive_fraction=float(np.mean([r['reward_descent_dot']>0 for r in rows])),
        reward_alignment_cosine=summary([r['cosine_ot_descent_reward_gradient'] for r in rows]),
        optimization_reward_gain=ci([r['gain'] for r in rows]),
        fraction_reward_improved=float(np.mean([r['gain']>0 for r in rows])),
        median_relative_ot_reduction=float(np.median([1-r['optimized_ot']/r['initial_ot'] for r in rows])),
        max_preservation=max(r['preservation'] for r in rows),
        anchor_stability={str(n):summary([r['anchor_bootstrap'][str(n)]['mean_squared_top_direction_cosine'] for r in rows]) for n in [2,4,8,64,128]},records=rows)
    (HERE/'head-controls.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':main()
