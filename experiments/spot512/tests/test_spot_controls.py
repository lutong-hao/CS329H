import copy
import pytest
import torch
from experiments.spot512.spot_controls import metric_roots,loss_and_cotangents,propose,finish_candidate,set_candidate,acceptable,converged_sinkhorn,ensure_descent

def test_uphill_momentum_gets_descent_fallback_and_rejection_restores_state():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));opt=torch.optim.AdamW([p],lr=.1,weight_decay=0)
    b,q,d,_=propose([p],opt,torch.tensor([1.,2.]));finish_candidate([p],opt,b,q,d,1.)
    gradient=torch.tensor([-.01,-.02]);b,q,d,_=propose([p],opt,gradient)
    assert float(gradient@d[0])>0
    fixed,kind=ensure_descent([p],b,q,d,gradient)
    assert kind=='preconditioned_gradient_fallback' and float(gradient@fixed[0])<0
    set_candidate([p],b,fixed,.5);finish_candidate([p],opt,b,q,fixed,None)
    assert torch.equal(p,b['parameters'][0])
    for k,v in b['optimizer']['state'][0].items():assert torch.equal(v,opt.state_dict()['state'][0][k])

def test_sinkhorn_identity_translation_and_permutation():
    torch.manual_seed(22);x=torch.randn(12,3,dtype=torch.double);y=torch.randn(9,3,dtype=torch.double)
    assert abs(float(converged_sinkhorn(x,x)))<1e-12
    base=converged_sinkhorn(x,y)
    assert torch.allclose(base,converged_sinkhorn(x[torch.randperm(12)],y[torch.randperm(9)]),atol=1e-9,rtol=0)
    assert torch.allclose(base,converged_sinkhorn(x+4,y+4),atol=1e-9,rtol=0)

def test_rejection_restores_existing_adam_state():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));opt=torch.optim.AdamW([p],lr=.1,weight_decay=0)
    b,q,d,_=propose([p],opt,torch.tensor([3.,4.]));finish_candidate([p],opt,b,q,d,1.)
    b,q,d,_=propose([p],opt,torch.tensor([-2.,1.]));set_candidate([p],b,d,.1);finish_candidate([p],opt,b,q,d,None)
    assert torch.equal(p,b['parameters'][0])
    state=opt.state_dict()
    for key,value in b['optimizer']['state'][0].items():assert torch.equal(value,state['state'][0][key])

def test_covariance_metric_gradient_with_nonzero_drift():
    torch.manual_seed(8);x=torch.randn(4,5,dtype=torch.double);ref=x+.1*torch.randn_like(x)
    target=torch.randn(6,5,dtype=torch.double);u=torch.linalg.qr(torch.randn(5,2,dtype=torch.double)).Q
    roots=.2*torch.eye(2,dtype=torch.double)[None];a=torch.randn(5,5,dtype=torch.double);precision=a@a.T+.1*torch.eye(5,dtype=torch.double)
    v=torch.randn_like(x);h=1e-5
    def loss(f):return loss_and_cotangents([f],[ref],[target],u,roots,preservation_precision=precision)
    base,g=loss(x);fd=(loss(x+h*v)[0]['total']-loss(x-h*v)[0]['total'])/(2*h)
    assert abs(fd-float((g[0]*v).sum()))<1e-7
    assert base['raw_preservation']>0 and base['preservation']>0

def test_pooling_retains_trace_and_increases_orientation_coverage():
    h=torch.tensor([[[2.,0.],[0.,0.]],[[0.,0.],[0.,6.]]],dtype=torch.float64)
    mixed,root,pool=metric_roots(h,1.)
    assert torch.allclose(mixed.diagonal(dim1=-2,dim2=-1).sum(-1),torch.tensor([2.,6.],dtype=h.dtype))
    assert torch.allclose(root@root,mixed)
    assert torch.linalg.matrix_rank(pool)==2
    assert torch.allclose(metric_roots(h,0.)[0],h)

def test_loss_gradient_matches_finite_difference_with_ragged_banks():
    torch.manual_seed(4);dtype=torch.float64
    xs=[torch.randn(n,5,dtype=dtype) for n in [3,7]];refs=[x.clone() for x in xs]
    targets=[torch.randn(n,5,dtype=dtype) for n in [6,4]];u=torch.linalg.qr(torch.randn(5,2,dtype=dtype)).Q
    roots=torch.eye(2,dtype=dtype).repeat(2,1,1);v=[torch.randn_like(x) for x in xs]
    base,g=loss_and_cotangents(xs,refs,targets,u,roots)
    eps=1e-5
    a=loss_and_cotangents([x+eps*d for x,d in zip(xs,v)],refs,targets,u,roots)[0]['total']
    b=loss_and_cotangents([x-eps*d for x,d in zip(xs,v)],refs,targets,u,roots)[0]['total']
    assert abs((a-b)/(2*eps)-sum(float((q*d).sum()) for q,d in zip(g,v)))<1e-5
    assert base['preservation']==0

def test_rejection_restores_parameters_moments_and_counter():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));opt=torch.optim.AdamW([p],lr=.1,weight_decay=0)
    for _ in range(2):
        before,proposed,delta,norm=propose([p],opt,torch.tensor([3.,4.]))
        set_candidate([p],before,delta,.5)
        finish_candidate([p],opt,before,proposed,delta,None)
        assert torch.equal(p,torch.tensor([1.,2.])) and not opt.state

def test_accepted_scaled_step_advances_moments_once():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));opt=torch.optim.AdamW([p],lr=.1,weight_decay=0)
    before,proposed,delta,_=propose([p],opt,torch.tensor([3.,4.]))
    for a in [1.,.5,.1]:set_candidate([p],before,delta,a)
    finish_candidate([p],opt,before,proposed,delta,.1)
    assert torch.equal(p,before['parameters'][0]+.1*delta[0])
    assert float(opt.state[p]['step'])==1

@pytest.mark.parametrize('after,passed',[
 ({'total':.9,'feature_drift_squared':.1},True),
 ({'total':1.1,'feature_drift_squared':.1},False),
 ({'total':.9,'feature_drift_squared':2.},False),
 ({'total':float('nan'),'feature_drift_squared':.1},False)])
def test_acceptance_checks_both_loss_and_drift(after,passed):
    assert acceptable({'total':1.},after,1.) is passed
