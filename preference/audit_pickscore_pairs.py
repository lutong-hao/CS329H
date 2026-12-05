"""Independent array/identity checks for the completed PickScore extension."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--teacher',type=Path,required=True)
    a=p.parse_args();read=lambda path:json.loads(path.read_text())
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    t=np.load(a.teacher/'teacher-scores.npz');d=np.load(a.run/'image-scores.npz');text=np.load(a.run/'pickscore-text.npz')
    identity=read(a.teacher/'identity.json');report=read(a.teacher/'analysis.json')
    for filename,key in [('validation-rows.jsonl','rows_sha256'),('image-scores.npz','student_scores_sha256'),('pickscore-text.npz','text_sha256')]:
        assert hashlib.sha256((a.run/filename).read_bytes()).hexdigest()==identity[key]
    assert identity['teacher_sha256']==read(a.run/'pickscore-concepts.json')['checkpoint_sha256']
    assert len(rows)==6000 and len(t['image_keys'])==8282
    assert t['pair_ids'].tolist()==[r['pair_id'] for r in rows]
    np.testing.assert_array_equal(t['labels'],d['labels']);np.testing.assert_array_equal(t['prompt_ids'],d['prompt_ids'])
    for i,r in enumerate(rows):assert t['image_keys'][t['image_indices'][i]].tolist()==r['images']
    np.testing.assert_allclose(np.linalg.norm(t['embeddings'],axis=1),1,atol=2e-6)
    lookup={p:i for i,p in enumerate(text['prompt_ids'])}
    tx=text['prompt_embeddings'][[lookup[r['prompt']] for r in rows]].astype(np.float64)
    recomputed=np.einsum('nkd,nd->nk',t['embeddings'][t['image_indices']].astype(np.float64),tx)*float(text['logit_scale'])
    np.testing.assert_allclose(recomputed,t['scores'],rtol=1e-6,atol=1e-5)
    margins=np.column_stack([d['native'][:,0]-d['native'][:,1],d['scores'][:,:,0]-d['scores'][:,:,1],t['scores'][:,0]-t['scores'][:,1]])
    oriented=margins*(2*d['labels']-1)[:,None]
    correct=(oriented>0).astype(float)+.5*(oriented==0)
    np.testing.assert_allclose(correct.mean(0),report['accuracy']['pair_weighted']['estimate'],atol=1e-12)
    for i,c in enumerate(report['comparisons']):
        np.testing.assert_allclose((correct[:,4]-correct[:,i+1]).mean(),c['teacher_minus_student_accuracy']['estimate'],atol=1e-12)
        assert c['outcome_counts'][0]==int(((correct[:,4]==1)&(correct[:,i+1]==0)).sum())
        assert c['outcome_counts'][1]==int(((correct[:,4]==0)&(correct[:,i+1]==1)).sum())
        assert sum(c['outcome_counts'])==len(rows)
    g=np.load(a.teacher/'teacher-geometry.npz');old=np.load(a.run/'geometry.npz')
    assert g['projections'].shape==(128,40)
    np.testing.assert_array_equal(g['prompt_ids'],old['prompt_ids']);np.testing.assert_array_equal(g['images'],old['images'])
    assert np.isfinite(g['projections']).all()
    assert np.all(abs(g['projections'])<=g['reward_norm'][:,None]*(1+1e-5))
    checks=read(a.teacher/'geometry-protocol.json')['finite_difference_checks']
    error=max(abs(c['analytic']-c['finite_difference'])/max(abs(c['analytic']),1e-10) for c in checks)
    assert error<.02
    threshold=read(a.teacher/'benchmark.json')['near_tie_cosine_threshold']
    near=abs(t['cosine_scores'][:,0]-t['cosine_scores'][:,1])<threshold
    both_precise=t['fp32_images'][t['image_indices']].all(1)
    assert t['fp32_images'][t['image_indices'][t['initial_near_tie_pairs']]].all()
    result=dict(status='passed',pairs=6000,unique_images=8282,identities_and_image_order_verified=True,
        maximum_score_reconstruction_error=float(abs(recomputed-t['scores']).max()),
        geometry_same_128_anchors=True,maximum_geometry_finite_difference_relative_error=float(error),
        final_near_tie_pairs_without_both_fp32_images=int((near&~both_precise).sum()),
        pair_accuracy_and_disagreement_counts_recomputed=True)
    (a.teacher/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
