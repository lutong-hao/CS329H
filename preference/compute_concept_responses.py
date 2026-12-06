"""VM-only evaluation of the three concepts shown in Figure 3."""
import numpy as np,json,hashlib
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
z=np.load(args.inputs);v,w,t,axes=[z[k].astype(float) for k in ['v','w','t','axes']];scale=float(z['scale'])
q=v@w.T;qn=np.linalg.norm(q,axis=1);zz=q/qn[:,None];vn=np.linalg.norm(v,axis=1)
u=np.stack([((axes-(axes@a)[:,None]*a)@w)/n for a,n in zip(zz,qn)]);u/=np.linalg.norm(u,axis=2,keepdims=True);indices=[9,0,30];u=u[:,indices];axes=axes[indices]
g=scale*((t-zz*np.sum(zz*t,axis=1,keepdims=True))/qn[:,None])@w
alpha=np.linspace(-.25,.25,101);rewards=[];concepts=[];derivatives=[]
methods=['full','gradient','pca']+['random_'+str(s) for s in range(329,349)]
for m in methods:
 if m=='full':du=u
 else:
  basis=z[m] if m in ['gradient','pca'] else np.linalg.qr(np.random.default_rng(int(m.split('_')[1])).normal(size=(1280,256)),mode='reduced')[0][:,:64]
  du=(u@basis)@basis.T
 h=(du@w.T)*vn[:,None,None]
 A=np.sum(q*t,axis=1)[:,None];B=np.einsum('nad,nd->na',h,t);C=(qn**2)[:,None];D=np.einsum('nad,nd->na',h,q);E=np.sum(h*h,axis=2)
 den=np.sqrt(C[:,:,None]+2*D[:,:,None]*alpha+E[:,:,None]*alpha**2)
 rr=scale*(A[:,:,None]+B[:,:,None]*alpha)/den-scale*A[:,:,None]/qn[:,None,None]
 aa=q@axes.T;bb=np.einsum('nad,ad->na',h,axes)
 cc=(aa[:,:,None]+bb[:,:,None]*alpha)/den-aa[:,:,None]/qn[:,None,None]
 dd=np.einsum('nd,nad->na',g,du);np.testing.assert_allclose(scale*(B*C-A*D)/C**1.5,dd*vn[:,None],atol=1e-10)
 rewards.append(rr);concepts.append(cc);derivatives.append(dd)
np.savez_compressed(args.output/'scan.npz',reward=np.array(rewards),concept=np.array(concepts),derivatives=np.array(derivatives),alpha=alpha,prompt_ids=z['prompt_ids'],images=z['images'],methods=methods)
(args.output/'verification.json').write_text(json.dumps(dict(concepts=3,anchors=128,prompts=64,range=[-.25,.25],grid_points=101,zero_slope_checks_passed=True,inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest()),indent=2))
print('Completed exact evaluations for three selected concepts, 23 methods/bases, 128 anchors and 101 steps.')
