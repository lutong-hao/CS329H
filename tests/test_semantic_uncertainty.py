import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'preference'))
from semantic_uncertainty import direction_agreement,cluster_accuracy,correlation_bounds


class UncertaintyTests(unittest.TestCase):
    def pairs(self):
        return [dict(wording_id=str(f),context_id=str(c),positive='p',negative='n') for f in range(3) for c in range(8)]

    def test_identical_directions(self):
        p=np.tile([1.,0.],(24,1));r,_=direction_agreement(p,-p,self.pairs(),100)
        self.assertAlmostEqual(r['mean_pairwise_cosine'],1)
        self.assertAlmostEqual(r['crossed_resampling']['radius95_degrees'],0,places=5)

    def test_shared_scene_similarity_does_not_imply_direction_agreement(self):
        p=np.zeros((24,25));p[:,0]=10;p[:,1:]=np.eye(24)
        n=p.copy();n[:,1:]*=-1
        r,_=direction_agreement(p,n,self.pairs(),100)
        self.assertGreater(r['positive_description_mean_cosine'],.98)
        self.assertAlmostEqual(r['mean_pairwise_cosine'],0)
        self.assertAlmostEqual(r['resultant_length'],1/np.sqrt(24))

    def test_family_opposition_and_context_stability(self):
        p=np.tile([1.,0.],(24,1));p[16:]*=-1
        r,_=direction_agreement(p,-p,self.pairs(),200)
        self.assertEqual(r['minimum_wording_holdout_cosine'],-1)
        self.assertAlmostEqual(r['context_resampling']['radius95_degrees'],0,places=5)
        self.assertGreater(r['crossed_resampling']['radius95_degrees'],179)

    def test_accuracy_weights_clusters_but_preserves_pair_estimand(self):
        r,p,boot=cluster_accuracy(np.array([[1.],[1.],[0.]]),np.array(['a','a','b']),100)
        self.assertAlmostEqual(r['estimate'][0],2/3)
        self.assertAlmostEqual(p['estimate'][0],.5)
        self.assertTrue(np.isfinite(boot).all())

    def test_simultaneous_band_and_known_correlation(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(100,5));y=x[:,0]+rng.normal(size=100)
        r=correlation_bounds(x,y,np.arange(100),300)
        band=np.array(r['simultaneous_ci95']);point=np.array(r['estimate'])
        self.assertTrue((band[:,0]<=point).all() and (point<=band[:,1]).all())
        self.assertGreater(point[0],.5)


if __name__=='__main__':unittest.main()
