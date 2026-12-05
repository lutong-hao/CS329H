import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'preference'))
from analyze_pickscore_subspace import reward_gradient,top_basis,mapped_basis


class SubspaceTests(unittest.TestCase):
    def test_uncentered_second_moment_recovers_dominant_direction(self):
        g=np.array([[5.,1.,0.],[5.,-1.,0.],[5.,0.,1.],[5.,0.,-1.]])
        vals,u=top_basis(g,2)
        self.assertAlmostEqual(vals[0],25.)
        self.assertAlmostEqual(abs(u[0,0]),1.)
        with self.assertRaises(ValueError):top_basis(np.ones((8,5)),3)

    def test_reward_gradient_finite_difference_and_radial_null(self):
        rng=np.random.default_rng(17);v=rng.normal(size=(3,9));w=rng.normal(size=(6,9));t=rng.normal(size=(3,6));t/=np.linalg.norm(t,axis=1,keepdims=True)
        g=reward_gradient(v,w,t,7.)
        h=rng.normal(size=v.shape);eps=1e-5
        def score(x):
            q=x@w.T;return 7*np.sum(q/np.linalg.norm(q,axis=1,keepdims=True)*t,axis=1)
        np.testing.assert_allclose((score(v+eps*h)-score(v-eps*h))/(2*eps),np.sum(g*h,axis=1),rtol=1e-6,atol=1e-8)
        np.testing.assert_allclose(np.sum(g*v,axis=1),0,atol=1e-12)

    def test_mapped_subspace_and_full_projection_identity(self):
        rng=np.random.default_rng(9);w=rng.normal(size=(8,12));u=np.linalg.qr(rng.normal(size=(12,4)))[0]
        q=mapped_basis(w,u)
        np.testing.assert_allclose(q.T@q,np.eye(4),atol=1e-12)
        np.testing.assert_allclose(q@q.T@w@u,w@u,atol=1e-12)
        x=rng.normal(size=(5,8));a=rng.normal(size=(3,8));full=np.linalg.qr(rng.normal(size=(8,8)))[0]
        np.testing.assert_allclose((x@full)@(a@full).T,x@a.T,atol=1e-12)


if __name__=='__main__':unittest.main()
