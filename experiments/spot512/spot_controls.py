"""Loss geometry and transactional proposal acceptance, independently CPU-testable."""
import copy
import torch
from geomloss import SamplesLoss

def converged_ot(x,y,epsilon=.05,tolerance=1e-11,max_iterations=100000):
    """Uniform balanced entropic OT, KL(P|a*b), envelope gradient.
    Solve in float64 and reject unconverged marginals. Both sides of a self
    coupling remain differentiable; no diagonal or detached-right shortcut.
    The returned scalar is the primal objective, not just transport work.
    """
    x=x.double();y=y.double();cost=(x[:,None,:]-y[None,:,:]).square().sum(-1)/2
    with torch.no_grad():
        c=cost.detach();n,m=c.shape
        la=c.new_tensor(-__import__('math').log(n));lb=c.new_tensor(-__import__('math').log(m))
        f=torch.zeros(n,device=c.device,dtype=c.dtype);g=torch.zeros(m,device=c.device,dtype=c.dtype)
        symmetric=n==m and torch.equal(x.detach(),y.detach())
        for iteration in range(max_iterations):
            if symmetric:
                f=.5*(f-epsilon*torch.logsumexp(lb+(f[None,:]-c)/epsilon,dim=1));g=f
            else:
                f=-epsilon*torch.logsumexp(lb+(g[None,:]-c)/epsilon,dim=1)
                g=-epsilon*torch.logsumexp(la+(f[:,None]-c)/epsilon,dim=0)
            if iteration%10==9:
                logp=la+lb+(f[:,None]+g[None,:]-c)/epsilon;p=logp.exp()
                residual=max(float((p.sum(1)-1/n).abs().max()),float((p.sum(0)-1/m).abs().max()))
                if residual<tolerance:break
        else:raise RuntimeError(f'Sinkhorn did not converge: residual={residual}')
        value=(p*c+epsilon*p*(logp-la-lb)).sum()
    envelope=(p*cost).sum()
    return value+envelope-envelope.detach()

def converged_sinkhorn(x,y):
    return converged_ot(x,y)-.5*converged_ot(x,x)-.5*converged_ot(y,y)

def metric_roots(local, mixing=0.):
    """Pool unit-trace metrics equally across training prompts, retain each scale.
    mixing=0 is the original local metric; mixing=1 has one common orientation
    while restoring each prompt's trace. Equal trace does not guarantee equal
    empirical cost/gradient scale or equal balance with preservation. Held-out
    matrices must never be included in the pooled average.
    """
    if not 0<=mixing<=1:raise ValueError('mixing outside[0,1]')
    trace=local.diagonal(dim1=-2,dim2=-1).sum(-1)
    if not torch.all(trace>0):raise ValueError('Nonpositive metric trace')
    pooled=(local/trace[:,None,None]).mean(0)
    mixed=(1-mixing)*local+mixing*trace[:,None,None]*pooled
    ev,v=torch.linalg.eigh(mixed.double());root=(v*ev.clamp_min(0).sqrt().unsqueeze(-2))@v.transpose(-1,-2)
    return mixed,root.to(local.dtype),pooled

def loss_and_cotangents(features,refs,targets,u,roots,weight=.01,weak_weight=0.,strong_vectors=None,solver='converged',preservation_precision=None):
    leaves=[f.detach().requires_grad_(True) for f in features]
    sink=SamplesLoss('sinkhorn',p=2,blur=.05**.5,debias=True,scaling=.8,backend='tensorized')
    ts=[];ps=[];rawps=[];ws=[];ds=[];k=u.shape[1]
    for i,(f,r,t) in enumerate(zip(leaves,refs,targets)):
        z=(f@u)@roots[i]*(2/k)**.5;y=(t@u)@roots[i]*(2/k)**.5
        # GeomLoss0.2.6 changes global grad mode; contain the side effect.
        with torch.enable_grad():term=converged_sinkhorn(z,y) if solver=='converged' else sink(z,y)
        ts.append(term);delta=f-r;projected=delta@u
        outside=delta-projected@u.T
        rawps.append(outside.square().sum(-1).mean())
        ps.append(outside.square().sum(-1).mean() if preservation_precision is None else ((outside@preservation_precision)*outside).sum(-1).mean())
        if strong_vectors is not None:
            v=strong_vectors[i];weak=projected-(projected@v)@v.T
            ws.append(weak.square().sum(-1).mean())
        else:ws.append(projected.sum()*0)
        ds.append(delta.square().sum(-1).mean())
    t,p,w,d=[torch.stack(x).mean() for x in (ts,ps,ws,ds)]
    total=t+weight*p+weak_weight*w
    grads=torch.autograd.grad(total,leaves)
    return {'transport':float(t.detach()),'preservation':float(p.detach()),'raw_preservation':float(torch.stack(rawps).mean().detach()),'weak_preservation':float(w.detach()),
            'total':float(total.detach()),'feature_drift_squared':float(d.detach()),
            'per_prompt':[{'transport':float(a.detach()),'preservation':float(b.detach()),'weak_preservation':float(c.detach()),'feature_drift_squared':float(e.detach())} for a,b,c,e in zip(ts,ps,ws,ds)]},[g.detach() for g in grads]

def snapshot(params,optimizer):
    return {'parameters':[p.detach().clone() for p in params],'optimizer':copy.deepcopy(optimizer.state_dict())}
def restore(params,optimizer,state):
    with torch.no_grad():
        for p,p0 in zip(params,state['parameters']):p.copy_(p0)
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']));optimizer.zero_grad(set_to_none=True)
def propose(params,optimizer,gradient,clip=1.):
    before=snapshot(params,optimizer);offset=0
    for p in params:
        n=p.numel();p.grad=gradient[offset:offset+n].reshape(p.shape).to(p).clone();offset+=n
    if offset!=gradient.numel():raise ValueError('Gradient size mismatch')
    norm=torch.nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True);optimizer.step()
    proposed=snapshot(params,optimizer)
    delta=[p1-p0 for p1,p0 in zip(proposed['parameters'],before['parameters'])]
    restore(params,optimizer,before)
    return before,proposed,delta,float(norm)
def set_candidate(params,before,delta,scale):
    with torch.no_grad():
        for p,p0,d in zip(params,before['parameters'],delta):p.copy_(p0+scale*d)

def ensure_descent(params,before,proposed,delta,gradient):
    """Replace an uphill Adam momentum direction with a preconditioned gradient.
    Moments still record the observed gradient, and rejection still restores
    both parameters and all moments. This is a fallback proposal, not Adam.
    """
    flat=torch.cat([d.detach().reshape(-1).cpu() for d in delta])
    if float(gradient.double()@flat.double())<0:return delta,'adam'
    state=proposed['optimizer'];order=[i for group in state['param_groups'] for i in group['params']]
    denom=torch.cat([state['state'][i]['exp_avg_sq'].detach().sqrt().reshape(-1).cpu() for i in order]).clamp_min(1e-8)
    direction=-gradient/denom
    if direction.norm()==0:return delta,'zero_gradient'
    direction=direction*(flat.norm()/direction.norm())
    pieces=direction.split([p.numel() for p in params]);fixed=[]
    with torch.no_grad():
        for p,p0,d in zip(params,before['parameters'],pieces):
            candidate=p0+d.reshape(p.shape).to(p);fixed.append(candidate-p0)
    return fixed,'preconditioned_gradient_fallback'
def finish_candidate(params,optimizer,before,proposed,delta,scale):
    if scale is None:restore(params,optimizer,before);return
    # Accepted movement is scaled, but moments correspond to the observed gradient.
    # Only accepted proposals advance the optimizer counter. Rejections roll back.
    optimizer.load_state_dict(copy.deepcopy(proposed['optimizer']))
    set_candidate(params,before,delta,scale);optimizer.zero_grad(set_to_none=True)
def acceptable(before,after,drift_cap,minimum_decrease=1e-7):
    return bool(after['total']<=before['total']-minimum_decrease and
                after['feature_drift_squared']<=drift_cap and
                all(torch.isfinite(torch.tensor(v)) for v in [after['total'],after['feature_drift_squared']]))
