"""CPU-only target-weighting probes. The primary GPU objective stays uniform."""
import torch

def preference_weights(scores,minimum_ess_fraction=.5,max_inverse_temperature=10.):
 scores=scores.detach().double();n=len(scores);low,high=0.,max_inverse_temperature
 for _ in range(60):
  beta=(low+high)/2;weights=torch.softmax(beta*(scores-scores.max()),dim=0)
  if float(1/weights.square().sum())>=n*minimum_ess_fraction:low=beta
  else:high=beta
 return torch.softmax(low*(scores-scores.max()),dim=0),low

def weighted_ot(x,y,a,b,epsilon=.05,tolerance=1e-11,max_iterations=100000):
 x=x.double();y=y.double();a=a.detach().double();b=b.detach().double()
 assert (a>0).all() and (b>0).all() and abs(float(a.sum())-1)<1e-10 and abs(float(b.sum())-1)<1e-10
 cost=(x[:,None,:]-y[None,:,:]).square().sum(-1)/2
 with torch.no_grad():
  c=cost.detach();la=a.log();lb=b.log();f=torch.zeros_like(a);g=torch.zeros_like(b)
  symmetric=x.shape==y.shape and torch.equal(x.detach(),y.detach()) and torch.equal(a,b)
  for iteration in range(max_iterations):
   if symmetric:f=.5*(f-epsilon*torch.logsumexp(lb[None,:]+(f[None,:]-c)/epsilon,dim=1));g=f
   else:
    f=-epsilon*torch.logsumexp(lb[None,:]+(g[None,:]-c)/epsilon,dim=1)
    g=-epsilon*torch.logsumexp(la[:,None]+(f[:,None]-c)/epsilon,dim=0)
   if iteration%10==9:
    logp=la[:,None]+lb[None,:]+(f[:,None]+g[None,:]-c)/epsilon;p=logp.exp()
    residual=max(float((p.sum(1)-a).abs().max()),float((p.sum(0)-b).abs().max()))
    if residual<tolerance:break
  else:raise RuntimeError(f'Weighted OT marginals did not converge: {residual}')
  value=(p*c+epsilon*p*(logp-la[:,None]-lb[None,:])).sum()
 envelope=(p*cost).sum()
 return value+envelope-envelope.detach()

def weighted_sinkhorn(x,y,a,b):
 return weighted_ot(x,y,a,b)-.5*weighted_ot(x,x,a,a)-.5*weighted_ot(y,y,b,b)
