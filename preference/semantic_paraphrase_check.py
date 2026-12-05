"""Check whether real-image associations persist across entire wording families."""
import argparse
import json
from pathlib import Path
import numpy as np
from frozen_sweep_common import FrozenCache
from semantic_statistics import unit, weighted_correlation, mean_interval


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    a=p.parse_args();read=lambda n:json.loads((a.run/n).read_text())
    bank=read('concept-bank.json'); heads=read('checkpoints.json')
    rows=[json.loads(s) for s in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    d=np.load(a.run/'image-scores.npz'); t=np.load(a.run/'siglip-text.npz')
    cache=FrozenCache(a.root)
    z=np.stack([unit(cache.take('image_pooled',[r['images'][s] for r in rows]).numpy()) for s in (0,1)],axis=1)
    differences=unit(t['positive'])-unit(t['negative'])
    family_axes=[]
    for f in ['wording-01','wording-02','wording-03']:
        family_axes.append(unit(np.stack([differences[i,np.array([p['wording_id']==f for p in c['pairs']])].mean(0) for i,c in enumerate(bank['concepts'])])))
    scores=np.einsum('nsd,fad->nsfa',z,np.array(family_axes))
    x=scores[:,0]-scores[:,1]
    held=np.array([not r['explanation_fit'] for r in rows]);ids=d['prompt_ids'][held]
    y=d['scores'][:,:,0]-d['scores'][:,:,1];native=d['native'][:,0]-d['native'][:,1]
    result=dict(note='Post-result robustness check prompted by weak wording-family stability; all three original families retained, none selected or rewritten.',concepts=[c['name'] for c in bank['concepts']],models={})
    for i,h in enumerate(heads):
        target=y[:,i]-h['native_weight']*native
        vals=[];cis=[]
        for f in range(3):
            r,ci=weighted_correlation(x[held,f],target[held],ids,draws=500)
            vals.append(r);cis.append(ci)
        vals=np.array(vals);cis=np.array(cis)
        all_positive=(cis[:,:,0]>0).all(0);all_negative=(cis[:,:,1]<0).all(0)
        result['models'][h['name']]=dict(family_correlations=vals.tolist(),family_bootstrap_95=cis.tolist(),
            same_sign_all_families=((vals>0).all(0)|(vals<0).all(0)).tolist(),
            all_family_intervals_same_side=(all_positive|all_negative).tolist(),
            conservative_abs_correlation=np.min(abs(vals),axis=0).tolist())
    np.savez_compressed(a.run/'paraphrase-image-scores.npz',semantic=scores,axes=np.array(family_axes))
    (a.run/'paraphrase-robustness.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PARAPHRASE_CHECK_COMPLETE',flush=True)


if __name__=='__main__':main()
