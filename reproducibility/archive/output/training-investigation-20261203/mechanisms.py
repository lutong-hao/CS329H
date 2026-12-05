"""Controlled CPU experiments; observed data and toy controls kept separate."""
import copy, json, math, sys
from pathlib import Path
import numpy as np
import torch
from geomloss import SamplesLoss
from investigate import ROOT,HERE,read_rows,recover,summary,ci

torch.set_num_threads(2)

def adam_control():
    """Observed norms, artificial directions: tests Adam algebra, not actual LoRA."""
    run=next(ROOT.glob('public1k64-pres1e-2-*/train.jsonl'))
    norms=[r['grad_norm'] for r in read_rows(run)]
    rng=torch.Generator().manual_seed(903)
    directions=torch.randn(len(norms),4096,generator=rng,dtype=torch.float64)
    directions += torch.randn(4096,generator=rng,dtype=torch.float64)*.3
    gradients=directions/directions.norm(dim=1,keepdim=True)*torch.tensor(norms)[:,None]
    outputs={};states={}
    for eps in [0.,1e-8]:
        params={}
        for clip in [1.,5.,10.]:
            p=torch.nn.Parameter(torch.zeros(4096,dtype=torch.float64))
            opt=torch.optim.AdamW([p],lr=1e-5,weight_decay=0,eps=eps)
            for i,g in enumerate(gradients):
                p.grad=g.clone();torch.nn.utils.clip_grad_norm_([p],clip);opt.step()
                if eps==1e-8 and clip==1. and i==199:
                    states={'p':p.detach().clone(),'opt':copy.deepcopy(opt.state_dict())}
            params[clip]=p.detach().clone()
        outputs[str(eps)]={str(c):dict(displacement_l2=float(p.norm()),
            relative_difference_vs_clip1=float((p-params[1.]).norm()/params[1.].norm())) for c,p in params.items()}
    branch={}
    for clip in [1.,5.,10.]:
        p=torch.nn.Parameter(states['p'].clone());opt=torch.optim.AdamW([p]);opt.load_state_dict(copy.deepcopy(states['opt']))
        p.grad=gradients[200].clone();torch.nn.utils.clip_grad_norm_([p],clip);opt.step()
        branch[str(clip)]=float((p-states['p']).norm())
    return dict(scope='Artificial gradient directions, actual run norm schedule; algebraic control, not a replay of LoRA training.',
        full_history=outputs,same_saved_clip1_history_next_step_displacement=branch,
        observed_min_raw_norm=min(norms),all_observed_norms_exceed_10=min(norms)>10)

def entropy_and_counts():
    rows=read_rows(next(ROOT.glob('public1k64-pres1e-2-*/evaluation.jsonl.gz')))
    rng=np.random.default_rng(329)
    # Preselected evenly spaced prompts, not picked using their outcomes.
    chosen=np.arange(0,len(rows),4)
    epsilons=[.05,.01,.005,.05/64,.0001]
    solvers={eps:SamplesLoss('sinkhorn',p=2,blur=math.sqrt(eps),scaling=.8,debias=True,backend='tensorized') for eps in epsilons}
    records=[]
    resampling=[]
    for i in chosen:
        row=rows[i];q,ids,_,_=recover(row)
        teacher=q[ids['teacher']];x=q[ids['original']].clone().requires_grad_(True)
        mean=float(.5*(x.mean(0)-teacher.mean(0)).square().sum())
        losses={};gs={}
        for eps,solver in solvers.items():
            value=solver(x,teacher);gs[eps]=torch.autograd.grad(value,x)[0]
            losses[str(eps)]=dict(loss=float(value),mean_term=mean,
                                 gradient_norm=float(gs[eps].norm()),
                                 cosine_to_default=float(torch.nn.functional.cosine_similarity(gs[eps].flatten(),gs[.05].flatten(),dim=0)))
        # Exact rescaling changes BOTH the ground cost and entropy, not cost alone.
        scaled=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05*64),scaling=.8,debias=True,backend='tensorized')
        value=scaled(x*8,teacher*8)/64
        sg=torch.autograd.grad(value,x)[0]
        records.append(dict(prompt_id=row['prompt_id'],epsilon=losses,
            consistent_rescale_loss_error=abs(float(value)-losses[str(.05)]['loss']),
            consistent_rescale_gradient_relative_error=float((sg-gs[.05]).norm()/gs[.05].norm())))
        # Vary only the available teacher subset. Student samples remain the four
        # recorded ones; this cannot measure eight fresh student samples.
        for count in [2,4,8,16,len(teacher)]:
            measurements=[];cosines=[];relative=[]
            for rep in range(32 if count<len(teacher) else 1):
                selected=rng.choice(len(teacher),count,replace=False)
                v=solvers[.05](x,teacher[selected]);g=torch.autograd.grad(v,x)[0]
                measurements.append(float(v));cosines.append(float(torch.nn.functional.cosine_similarity(g.flatten(),gs[.05].flatten(),dim=0)))
                relative.append(float((g-gs[.05]).norm()/gs[.05].norm()))
            resampling.append(dict(prompt_id=row['prompt_id'],teacher_count=count,full_teacher_count=len(teacher),
                mean_relative_gradient_error=float(np.mean(relative)),mean_gradient_cosine=float(np.mean(cosines)),
                loss_std=float(np.std(measurements)),loss_bias=float(np.mean(measurements))-losses[str(.05)]['loss']))
        if len(records)%10==0: print('entropy/sample-count prompts',len(records),flush=True)
    aggregate={str(eps):dict(mean_loss=np.mean([r['epsilon'][str(eps)]['loss'] for r in records]),
        mean_term_fraction=sum(r['epsilon'][str(eps)]['mean_term'] for r in records)/sum(r['epsilon'][str(eps)]['loss'] for r in records),
        gradient_cosine_to_default=summary([r['epsilon'][str(eps)]['cosine_to_default'] for r in records])) for eps in epsilons}
    counts={}
    for n in [2,4,8,16]:
        rr=[r for r in resampling if r['teacher_count']==n and r['full_teacher_count']>n]
        counts[str(n)]={k:summary([r[k] for r in rr]) for k in ['mean_relative_gradient_error','mean_gradient_cosine','loss_bias','loss_std']}
    return dict(prompts=len(records),epsilon_sweep=aggregate,teacher_subsampling=counts,
        normalization_check=dict(max_loss_error=max(r['consistent_rescale_loss_error'] for r in records),
          max_gradient_relative_error=max(r['consistent_rescale_gradient_relative_error'] for r in records)),records=records)

def prior_probe_evidence():
    p=ROOT.parent/'training-artifacts/method-audit/clipping-evidence.json'
    data=json.loads(p.read_text());records=[]
    for name,run in data['runs'].items():
        for r in run.get('probe',{}).get('records',[]):
            if r['phase']!='checkpoint':continue
            nt=r['transport_parameter_gradient_norm'];np_=r['weighted_preservation_parameter_gradient_norm'];c=r['parameter_gradient_cosine']
            # g_T dot (g_T + lambda g_P): negative means -combined worsens T locally.
            relative=1+np_/nt*c
            records.append(dict(run=name,prompt_id=r['prompt_id'],weighted_preservation_to_matching=np_/nt,
                cosine=c,matching_dot_combined_div_matching_norm_squared=relative,
                joint_negative_gradient_is_transport_descent=relative>0))
    return dict(scope='Earlier FP16 two-image runs; not the new FP32 64-anchor experiment; SGD-direction algebra, not actual Adam displacement.',records=records)

if __name__=='__main__':
    result=dict(adam=adam_control(),entropy_and_counts=entropy_and_counts(),prior_probe=prior_probe_evidence(),
                proposed_rh_preset=dict(rank=64,complement_dimension=1216,
                    equivalent_legacy_lambda_with_consistent_entropy=1/(64*1216),
                    relative_to_current_lambda001=1/(64*1216)/.01,
                    equivalent_legacy_epsilon_if_preset_keeps_epsilon005=.05/64,
                    interpretation='Removing /k and dividing preservation by d-k simultaneously alters both relative weighting and, unless epsilon is rescaled, the transport problem.'))
    (HERE/'mechanisms.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:({a:b for a,b in v.items() if a!='records'} if isinstance(v,dict) else v) for k,v in result.items()},indent=2))
