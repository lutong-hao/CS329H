import torch
from experiments.spot512.spot_controls import converged_sinkhorn
from experiments.spot512.weighted_target_controls import preference_weights,weighted_sinkhorn
torch.set_num_threads(2)

def test_nonuniform_marginal_directional_derivative():
 torch.manual_seed(57);x=(torch.randn(5,3,dtype=torch.double)*.2).requires_grad_();y=torch.randn(7,3,dtype=torch.double)*.2
 a=torch.softmax(torch.randn(5,dtype=torch.double),0);b=torch.softmax(torch.randn(7,dtype=torch.double),0)
 value=weighted_sinkhorn(x,y,a,b);gradient=torch.autograd.grad(value,x)[0]
 direction=torch.randn_like(x);direction/=direction.norm();epsilon=1e-5
 observed=float((weighted_sinkhorn(x.detach()+epsilon*direction,y,a,b)-weighted_sinkhorn(x.detach()-epsilon*direction,y,a,b))/(2*epsilon))
 predicted=float((gradient*direction).sum());assert abs(observed-predicted)/abs(predicted)<1e-5

def test_uniform_reduction_and_weighted_identity():
 torch.manual_seed(58);x=(torch.randn(5,3,dtype=torch.double)*.2).requires_grad_();y=torch.randn(7,3,dtype=torch.double)*.2
 a=torch.full((5,),.2,dtype=torch.double);b=torch.full((7,),1/7,dtype=torch.double)
 assert torch.allclose(weighted_sinkhorn(x,y,a,b),converged_sinkhorn(x,y),atol=1e-10,rtol=1e-10)
 a=torch.softmax(torch.randn(5,dtype=torch.double),0);value=weighted_sinkhorn(x,x.detach(),a,a)
 gradient=torch.autograd.grad(value,x)[0];assert abs(float(value))<1e-10 and float(gradient.abs().max())<1e-9

def test_preference_tilt_ess_and_support():
 scores=torch.tensor([0.,.1,.2,.3,.4,1.,2.,3.],dtype=torch.double);w,beta=preference_weights(scores)
 assert (w>0).all() and abs(float(w.sum())-1)<1e-12
 assert float(1/w.square().sum())>=len(w)/2-1e-10
 assert float(w@scores)>float(scores.mean()) and beta>0
