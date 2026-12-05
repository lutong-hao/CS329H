from pathlib import Path
import json,numpy as np,hashlib
out=Path('output/report-analysis-linear-20261205/evidence');r=json.loads((out/'linear_heads_repeated.json').read_text())
g=json.loads(Path('output/preference/semantic-expanded/run/full/cv-prompt-groups.json').read_text());keys=np.array(g['prompt_keys']);unique,inv=np.unique(keys,return_inverse=True)
s=np.load('output/preference/semantic-expanded/pickscore/teacher-scores.npz');y=s['labels'];images=s['image_indices'];np.testing.assert_array_equal(s['pair_ids'],g['pair_ids'])
pv=np.load(out/'linear_heads_repeated_prompt_metrics.npz');np.testing.assert_array_equal(pv['prompt_ids'],unique)
assert r['prompts']==len(unique)==1471 and r['pairs']==len(y)==6000
names=['gradient','pca','prompt_only','random','uncompressed'];models=0;max_error=0.;gradient_max=0.
def grouped(x,index,n):
 a=np.zeros((n,)+x.shape[1:]);np.add.at(a,index,x);counts=np.bincount(index,minlength=n)
 return a/np.maximum(counts,1).reshape((-1,)+(1,)*(x.ndim-1))
label_means=grouped(y[:,None],inv,len(unique))[:,0]
for repeat in range(3):
 seen=np.zeros(len(y),int)
 for fold in range(5):
  base=out/'repeated_folds'/f'repeat-{repeat}-fold-{fold}';d=json.loads(base.with_suffix('.json').read_text());a=np.load(base.with_suffix('.npz'));test=a['test_indices'];seen[test]+=1
  outer=a['outer_prompt_folds'];inner=a['inner_prompt_folds'];assert len(outer)==1471
  np.testing.assert_array_equal(test,np.flatnonzero(outer[inv]==fold));np.testing.assert_array_equal(inner<0,outer==fold)
  assert set(inner[outer!=fold])=={0,1,2}
  train=np.ones(len(y),bool);train[test]=False
  assert not set(images[train].reshape(-1))&set(images[test].reshape(-1))
  assert d['majority_side']==int(label_means[outer!=fold].mean()>=.5)
  for name in names:
   m=a[name].T;assert np.isfinite(m).all()
   acc=np.where(m==0,.5,(m>0)==y[test,None]);ll=np.logaddexp(0,m)-y[test,None]*m
   values=grouped(np.stack([acc,ll],-1),inv[test],len(unique));present=np.unique(inv[test]);error=float(abs(values[present]-pv[name][repeat,present]).max());max_error=max(max_error,error);assert error<1e-12
   for model in d['models'][name]:
    assert model['alpha']==d['alphas'][int(np.argmin(model['inner_log_losses']))]
    assert model['parameters']==2*model['rank'];assert model['optimization']['gradient_max']<2e-4
    gradient_max=max(gradient_max,model['optimization']['gradient_max']);models+=1
 assert (seen==1).all()
for name in names+['teacher','fixed_side']:
 for j,k in enumerate([1280] if name in ['uncompressed','teacher','fixed_side'] else r['ranks']):
  for mi,metric in enumerate(['accuracy','log_loss']):
   if name=='fixed_side' and mi==1:continue
   np.testing.assert_allclose(pv[name][:,:,j,mi].mean(),r['models'][name][str(k)][metric]['estimate'],atol=1e-12)
for j,k in enumerate(r['ranks']):
 for mi,metric in enumerate(['accuracy','log_loss']):
  delta=(pv['gradient'][:,:,j,mi]-pv['pca'][:,:,j,mi]).mean();np.testing.assert_allclose(delta,r['paired_gradient_minus_pca'][str(k)][metric]['estimate'],atol=1e-12)
assert models==r['final_head_fits']==975
joint_exclusions=[(k,m,v['simultaneous95']) for k,d in r['paired_gradient_minus_pca'].items() for m,v in d.items() if not v['simultaneous95'][0]<=0<=v['simultaneous95'][1]]
report=dict(status='passed',completed_outer_folds=15,final_head_fits=models,prompts=1471,pairs=6000,every_pair_evaluated_once_per_repetition=True,normalized_prompt_and_image_separation_verified=True,inner_selection_verified=True,prompt_metrics_recomputed_from_saved_margins=True,max_metric_error=max_error,max_final_optimization_gradient=gradient_max,simultaneous_contrasts_excluding_zero=joint_exclusions,code_sha256={p:hashlib.sha256(Path('preference',p).read_bytes()).hexdigest() for p in ['repeat_subspace_linear_heads.py','clean_subspace_coverage.py']})
(out/'repeated_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
