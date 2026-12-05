"""CPU counterfactual on REAL two-prompt SDXL/SD1.5 smoke features.
Not the public1k training bank and not realizable-image / LoRA training evidence.
Reconstructs exact PickScore head, validates saved scores/gradients, then tests
transport's feature-space descent and finite differences without sampling noise.
"""
from pathlib import Path
import hashlib,json,math,time
import numpy as np
import torch
from geomloss import SamplesLoss

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
GEO=ROOT/'output/distillation/gce-check/evidence/output/distillation/gce_smoke/geometry.pt'
PROJ=ROOT/'output/preference/semantic-expanded/pickscore/subspace/pooled-inputs.npz'
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
start=time.time()
a=torch.load(GEO,map_location='cpu',weights_only=True)
w=torch.tensor(np.load(PROJ)['visual_projection'],dtype=torch.float64)
f=torch.cat([a['teacher_features'],a['original_anchor_features']],1).double()
g=a['gradients'].double();r=torch.cat([a['teacher_scores'],a['original_scores']],1).double()
z=f@w.T;n=z.norm(dim=-1,keepdim=True);unit=z/n
h=torch.linalg.solve(w@w.T,(g@w.T).reshape(-1,1024).T).T.reshape(2,4,1024)
v_all=n*h+r[...,None]*unit
v=v_all.mean(1)
u=a['U'].double();roots=a['root'].double();hc=a['Hc'].double()
x0=a['original_anchor_features'].double();ys=a['teacher_features'].double()

def score(x,p):
    z=x@w.T
    return (torch.nn.functional.normalize(z,dim=-1)*v[p]).sum(-1)

def reward_grad(x,p):
    q=x.detach().requires_grad_();return torch.autograd.grad(score(q,p).mean(),q)[0]

def loss(x,y,p,kind='metric',epsilon=.05,scaling=.8):
    if kind=='metric':
        tx=x@u@roots[p]*math.sqrt(2/u.shape[1]);ty=y@u@roots[p]*math.sqrt(2/u.shape[1])
    elif kind=='euclidean':
        tx=x*math.sqrt(2/x.shape[-1]);ty=y*math.sqrt(2/y.shape[-1])
    elif kind=='subspace':
        tx=x@u*math.sqrt(2/u.shape[1]);ty=y@u*math.sqrt(2/u.shape[1])
    else:raise ValueError(kind)
    return SamplesLoss('sinkhorn',p=2,blur=math.sqrt(epsilon),debias=True,backend='tensorized',scaling=scaling)(tx.contiguous(),ty.contiguous())

def scalar(x):return float(x.detach())

records=[]
(OUT/'smoke-feature-records.jsonl').write_text('')
def emit(row):
    records.append(row)
    with (OUT/'smoke-feature-records.jsonl').open('a') as fh:fh.write(json.dumps(row)+'\n')

pred=torch.stack([score(f[p],p) for p in range(2)])
gpred=torch.stack([reward_grad(f[p],p)*4 for p in range(2)])
validation={'max_score_error':scalar((pred-r).abs().max()),'max_gradient_relative_error':scalar(((gpred-g).norm(dim=-1)/g.norm(dim=-1)).max()),'text_norms':v.norm(dim=-1).tolist(),'max_text_reconstruction_relative_disagreement':scalar(((v_all-v[:,None]).norm(dim=-1)/v.norm(dim=-1)[:,None]).max())}
assert validation['max_score_error']<1e-4 and validation['max_gradient_relative_error']<1e-5,validation
torch.save({'W':w,'scaled_text':v},OUT/'smoke-reconstructed-head.pt')
for p in range(2):
    x=x0[p];y=ys[p];rg=reward_grad(x,p)
    costs={}
    for kind in ['metric','euclidean','subspace']:
        costs[kind]=[]
        for epsilon in [.005,.05,.5]:
            for scaling in [.8,.95,.99]:
                q=x.clone().requires_grad_();val=loss(q,y,p,kind,epsilon,scaling)
                lg=torch.autograd.grad(val,q)[0];d=-lg/lg.norm()
                cosine=scalar((d*rg).sum()/rg.norm())
                fd=[]
                for step in [1e-2,1e-3,1e-4,1e-5]:
                    central=(loss(x+step*d,y,p,kind,epsilon,scaling)-loss(x-step*d,y,p,kind,epsilon,scaling))/(2*step)
                    analytic=(lg*d).sum()
                    fd.append({'step':step,'fd':scalar(central),'analytic':scalar(analytic),'relative_error':scalar((central-analytic).abs()/(analytic.abs()+1e-20))})
                emit({'test':'local_alignment_and_fd','prompt_id':p,'kind':kind,'epsilon':epsilon,'scaling':scaling,'loss':scalar(val),'gradient_norm':scalar(lg.norm()),'reward_gradient_norm':scalar(rg.norm()),'descent_reward_cosine':cosine,'predicted_score_gain_per_unit_step':scalar((rg*d).sum()),'fd':fd})
    # The losses' feature gradients occupy orthogonal subspaces, independent
    # of whether they conflict after multiplication by the sampler Jacobian.
    probe=(x+y)/2
    q=probe.clone().requires_grad_()
    lo=loss(q,y,p)
    complement=(q-x)-((q-x)@u)@u.T
    lp=complement.square().sum(-1).mean()
    go=torch.autograd.grad(lo,q,retain_graph=True)[0]
    gp=torch.autograd.grad(lp,q)[0]
    eigen=torch.linalg.eigvalsh(hc[p]).clamp_min(0)
    anchor_g=g[p]
    rg_unit=reward_grad(x,p)
    q=x.clone().requires_grad_();gg=torch.autograd.grad(loss(q,y,p),q)[0]
    finite_step={}
    for kind in ['metric','euclidean','subspace']:
        q=x.clone().requires_grad_();ggk=torch.autograd.grad(loss(q,y,p,kind),q)[0]
        direction=-ggk/ggk.norm()
        finite_step[kind]={'score_gains_at_feature_norm_025':(score(x+.25*direction,p)-score(x,p)).tolist(),'baseline_scores':score(x,p).tolist(),'per_image_directional_score_derivatives':(reward_grad(x,p)*len(x)*direction).sum(-1).tolist()}
    emit({'test':'geometry_mechanism','prompt_id':p,'local_eigenvalues':eigen.tolist(),'top_local_trace_fraction':scalar(eigen[-1]/eigen.sum()),'effective_rank':scalar(eigen.sum().square()/eigen.square().sum()),'teacher_gradient_squared_norm_mean':scalar(anchor_g[:2].square().sum(-1).mean()),'student_gradient_squared_norm_mean':scalar(anchor_g[2:].square().sum(-1).mean()),'anchor_reward_gradient_energy_retained':((anchor_g@u).square().sum(-1)/anchor_g.square().sum(-1)).tolist(),'ot_preservation_feature_gradient_cosine':scalar((go*gp).sum()/(go.norm()*gp.norm())),'ot_gradient_complement_fraction':scalar((go-(go@u)@u.T).norm()/go.norm()),'finite_steps':finite_step})
    # Check assignment endpoint score, including movement in the unpenalized
    # complement; these endpoints need not correspond to realizable images.
    for j in range(2):
        target=y.roll(j,0)
        diff=target-x;projected=x+(diff@u)@u.T
        emit({'test':'target_projection','prompt_id':p,'assignment_roll':j,'baseline_score':scalar(score(x,p).mean()),'teacher_endpoint_score':scalar(score(target,p).mean()),'projected_teacher_score':scalar(score(projected,p).mean()),'projected_feature_displacement_norm':scalar((projected-x).norm()),'full_feature_displacement_norm':scalar(diff.norm()),'metric_loss_projected_endpoint':scalar(loss(projected,y,p)),'metric_loss_teacher_endpoint':scalar(loss(target,y,p)),'preservation_at_projected_endpoint':scalar(((projected-x)-((projected-x)@u)@u.T).square().sum(-1).mean())})
    # Equal path-length opportunity for methods. Backtrack OT objective solely,
    # never reward-select the feature update. Direct reward arm is an oracle.
    for kind in ['metric','euclidean','subspace','reward_oracle']:
        x=x0[p].clone();trace=[];path=0
        for step in range(81):
            if step%5==0:
                trace.append({'step':step,'score':scalar(score(x,p).mean()),'displacement_norm':scalar((x-x0[p]).norm()),'path_length':path,'production_metric_loss':scalar(loss(x,ys[p],p))})
            if step==80:break
            q=x.detach().requires_grad_()
            objective=-score(q,p).mean() if kind=='reward_oracle' else loss(q,ys[p],p,kind)
            gradient=torch.autograd.grad(objective,q)[0]
            direction=-gradient/(gradient.norm()+1e-30)
            rate=.25
            for attempt in range(14):
                candidate=x+rate*direction
                newobjective=-score(candidate,p).mean() if kind=='reward_oracle' else loss(candidate,ys[p],p,kind)
                if newobjective<objective.detach():break
                rate*=.5
            else: rate=0;candidate=x
            x=candidate.detach();path+=rate
        emit({'test':'feature_descent','prompt_id':p,'kind':kind,'base_score':scalar(score(x0[p],p).mean()),'teacher_score':scalar(score(ys[p],p).mean()),'trace':trace})
(OUT/'smoke-feature-summary.json').write_text(json.dumps({'scope':'Real two-prompt rank4 smoke data, not public1k training; unconstrained feature oracle, no image/LoRA attainability claim','validation':validation,'provenance':{'geometry_path':str(GEO),'geometry_sha256':hashlib.sha256(GEO.read_bytes()).hexdigest(),'projection_path':str(PROJ),'projection_sha256':hashlib.sha256(PROJ.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch_version':torch.__version__,'dtype':'float64','threads':2},'protocol':a['protocol'],'elapsed_seconds':time.time()-start,'records':len(records)},indent=2))
print(json.dumps({'validation':validation,'seconds':time.time()-start,'records':len(records)},indent=2))
