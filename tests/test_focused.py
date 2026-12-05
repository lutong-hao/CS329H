import json
from pathlib import Path
import unittest

import torch
from synthetic.focused import flip_labels, preference_pool, OracleReward, ScaledReward
from synthetic.models import BilinearReward
from synthetic.transport import fit_geometry
from synthetic.world import World


class FocusedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = json.loads(Path('configs/smoke.json').read_text())
        self.world = World(self.cfg)

    def test_nested_flips_preserve_features_and_observation_probabilities(self):
        pool, uniforms = preference_pool(self.world,self.cfg,2000)
        data, u = pool['train'], uniforms['train']
        a, b = flip_labels(data,u,0.15), flip_labels(data,u,0.30)
        self.assertTrue(torch.all((a[3]!=data[3]) <= (b[3]!=data[3])))
        self.assertIs(a[0],data[0])
        self.assertIs(a[1],data[1])
        torch.testing.assert_close(b[4],0.3+0.4*data[4])
        torch.testing.assert_close(flip_labels(data,u,0)[3],data[3])

    def test_eval_data_do_not_depend_on_training_pool_size(self):
        a,_ = preference_pool(self.world,self.cfg,1000)
        b,_ = preference_pool(self.world,self.cfg,2000)
        for split in ['val','test']:
            for x,y in zip(a[split],b[split]):
                torch.testing.assert_close(x,y)

    def test_bilinear_reward_gradient_has_correct_orientation(self):
        model = BilinearReward(self.cfg['dim'])
        c = self.world.contexts['train'][:4]
        x = torch.randn_like(c,requires_grad=True)
        gradient = torch.autograd.grad(model(x,c).sum(),x)[0]
        torch.testing.assert_close(gradient,c@model.weight)
        self.assertEqual(sum(p.numel() for p in model.parameters()),self.cfg['dim']**2)

    def test_reward_scale_changes_geometry_quadratically(self):
        c = self.world.contexts['train']
        x = self.world.sample(c,'student',8)
        model = OracleReward(self.world.A)
        a = fit_geometry(model,x,c,2)
        b = fit_geometry(ScaledReward(model,2),x,c,2)
        torch.testing.assert_close(b['H'],4*a['H'])
        torch.testing.assert_close(b['U']@b['U'].T,a['U']@a['U'].T)


if __name__ == '__main__':
    unittest.main()
