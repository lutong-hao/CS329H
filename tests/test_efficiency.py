import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from synthetic.efficiency import budget_anchors, quantile_projections, ValidationEvaluator, select_penalty
from synthetic.models import Denoiser, Reward, freeze
from synthetic.run import adapt, fingerprint
from synthetic.transport import fit_geometry
from synthetic.world import World


class EfficiencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(37)

    def test_small_anchor_bank_uses_only_budgeted_points_with_equal_mixture_weight(self):
        teacher = torch.arange(8.).reshape(1,8,1)
        original = torch.full((1,64,1),100.)
        x = budget_anchors(teacher[:,:4],original)
        self.assertEqual(tuple(x.shape),(1,128,1))
        self.assertEqual(set(x[0,:64,0].tolist()),{0.,1.,2.,3.})
        self.assertTrue(all((x[0,:64,0]==i).sum()==16 for i in range(4)))
        torch.testing.assert_close(x[:,:64].mean(),teacher[:,:4].mean())
        torch.testing.assert_close(x[:,64:],original)

    def test_unequal_empirical_quantiles_and_validation_reference_endpoints(self):
        x = torch.tensor([[[0.],[2.]]])
        y = torch.tensor([[[0.],[1.],[2.],[3.]]])
        a = quantile_projections(x,torch.ones(1,1),4)
        self.assertAlmostEqual((a-y).square().mean().item(),.5)
        original = torch.randn(2,16,4)
        teacher = torch.randn(2,4,4)+1
        c = torch.randn(2,4)
        u = torch.eye(4)[:,:2]
        validator = ValidationEvaluator(c,original,teacher,torch.zeros_like(original),{'dim':4},u,16)
        result = validator.measure(original)
        self.assertAlmostEqual(result['teacher_error'],1.)
        self.assertAlmostEqual(result['preservation_error'],0.)
        result = validator.measure(teacher.repeat_interleave(4,dim=1))
        self.assertAlmostEqual(result['teacher_error'],0.,places=6)
        self.assertAlmostEqual(result['preservation_error'],1.,places=6)

    def test_selection_uses_validation_constraint_and_retains_infeasible_cases(self):
        rows = [dict({'lambda':a,'validation':{'teacher_error':b,'preservation_error':c},
                      'metrics':{'normalized_teacher_error':d}})
                for a,b,c,d in [(.1,.2,.03,0.),(1.,.3,.009,100.),(10.,.5,.002,0.)]]
        choice,ok = select_penalty(rows,.01)
        self.assertTrue(ok)
        self.assertEqual(choice['lambda'],1.)
        choice,ok = select_penalty(rows,.001)
        self.assertFalse(ok)
        self.assertEqual(choice['lambda'],10.)

    def test_learned_reward_validation_is_distribution_matching_not_reward_maximization(self):
        class CoordinateReward(torch.nn.Module):
            def forward(self,x,c):
                return x[...,0]
        original = torch.zeros(1,8,4)
        teacher = torch.ones(1,2,4)
        validator = ValidationEvaluator(torch.zeros(1,4),original,teacher,torch.zeros_like(original),
            {'dim':4},torch.eye(4)[:,:2],8,CoordinateReward())
        self.assertAlmostEqual(validator.measure(original)['utility_error'],1.)
        self.assertAlmostEqual(validator.measure(torch.ones_like(original))['utility_error'],0.)
        self.assertGreater(validator.measure(4*torch.ones_like(original))['utility_error'],1.)

    def test_checkpoint_callback_preserves_training_and_observes_completed_updates(self):
        cfg = json.loads(Path('configs/smoke.json').read_text())
        cfg.update(adapt_steps=3,adapt_log_every=3,sample_steps=3)
        world = World(cfg)
        c = world.contexts['train']
        bank = world.sample(c,'teacher',8)
        reward = freeze(Reward(cfg['dim'],16))
        geometry = fit_geometry(reward,bank,c,cfg['k'])
        original = freeze(Denoiser(cfg['dim'],16))
        initial_hash = fingerprint(original)
        snapshots = {}
        def on_step(step,model):
            snapshots[step] = fingerprint(model)
        with tempfile.TemporaryDirectory() as temporary:
            final = []
            for index,callback in enumerate([None,on_step]):
                directory = Path(temporary)/str(index)
                (directory/'checkpoints').mkdir(parents=True)
                model,_ = adapt(world,original,bank,geometry,cfg,
                    {'name':'test','geometry':'preference','lambda':.1},directory,
                    lambda *args,**kwargs:None,on_step=callback)
                final.append(fingerprint(model))
            self.assertEqual(final[0],final[1])
            self.assertEqual(final[1],snapshots[3])
            self.assertNotEqual(snapshots[1],initial_hash)
            self.assertEqual(fingerprint(original),initial_hash)


if __name__=='__main__':
    unittest.main()
