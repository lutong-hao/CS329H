"""Supplementary multi-seed random-subspace robustness, with the frozen fit split."""
import argparse
import json
from pathlib import Path
import numpy as np
from frozen_sweep_common import FrozenCache
from semantic_statistics import grouped, ridge_predict, unit


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    a=p.parse_args();read=lambda n:json.loads((a.run/n).read_text())
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    d=np.load(a.run/'image-scores.npz');heads=read('checkpoints.json');assoc=read('associations.json')
    cache=FrozenCache(a.root)
    z=[unit(cache.take('image_pooled',[r['images'][s] for r in rows]).numpy()) for s in (0,1)]
    dz=z[0]-z[1];native=d['native'][:,0]-d['native'][:,1]
    target=d['scores'][:,:,0]-d['scores'][:,:,1];ids=d['prompt_ids']
    train=np.array([r['explanation_fit'] for r in rows]);held=~train
    moments=grouped(np.stack([target[held],target[held]**2],axis=-1),ids[held]).mean(0)
    var=moments[:,1]-moments[:,0]**2
    records=[]
    for seed in range(330,350):
        axes=unit(np.random.default_rng(seed).normal(size=(40,dz.shape[1])))
        x=np.column_stack([native,dz@axes.T]);r2=[]
        for i in range(3):
            pred,_=ridge_predict(x,target[:,i],train,ids)
            err=grouped(((target[held,i]-pred[held])**2)[:,None],ids[held]).mean()
            r2.append(float(1-err/var[i]))
        records.append(dict(seed=seed,r2=r2))
        print('RANDOM_CONTROL',seed,r2,flush=True)
    values=np.array([r['r2'] for r in records]);summary={}
    for i,h in enumerate(heads):
        semantic=assoc['models'][h['name']]['explanatory_regression']['heldout_r2']['native_plus_concepts']
        summary[h['name']]=dict(semantic_r2=semantic,random_r2_mean=float(values[:,i].mean()),
            random_r2_min=float(values[:,i].min()),random_r2_max=float(values[:,i].max()),
            random_r2_5th_95th=np.quantile(values[:,i],[.05,.95]).tolist(),
            random_seeds_beaten=int((semantic>values[:,i]).sum()),additional_seeds=20)
    (a.run/'random-subspace-robustness.json').write_text(json.dumps(dict(
        note='Post-result robustness check over 20 additional frozen seeds (330–349); original seed 329 remains the primary comparator. Same 1,030/442 prompt split, ridge alpha 10, and 40 extra features. Seed range is variability across random bases, not a confidence interval over data.',
        records=records,models=summary),indent=2)+'\n')


if __name__=='__main__':main()
