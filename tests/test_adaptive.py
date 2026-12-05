import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from synthetic.adaptive import GeometryRefresh, broad_world, generated_pairs, quality
from synthetic.focused import OracleReward
from synthetic.models import Denoiser, Reward, freeze
from synthetic.run import adapt, fingerprint
from synthetic.transport import fit_geometry
from synthetic.world import World


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(32)
        self.cfg = json.loads(Path('configs/smoke.json').read_text())
        self.cfg.update(adapt_steps=3,adapt_log_every=3,sample_steps=3)
        self.world = World(self.cfg)
        self.c = self.world.contexts['train']
        self.original = freeze(Denoiser(self.cfg['dim'],16))
        self.anchors = self.world.sample(self.c,'teacher',8)

    def refresher(self, reward, mode):
        initial = fit_geometry(reward,self.anchors,self.c,self.cfg['k'])
        return GeometryRefresh(reward,self.original,self.anchors,self.c,self.cfg,mode,1,initial),initial

    def test_oracle_geometry_is_distribution_independent(self):
        reward = OracleReward(self.world.A)
        refresh,initial = self.refresher(reward,'refresh_current')
        current = copy.deepcopy(self.original)
        with torch.no_grad():
            current.net[-1].bias.add_(10)
        actual = refresh(1,current,initial)
        for key in ['H','Hc']:
            torch.testing.assert_close(actual[key],initial[key],atol=2e-6,rtol=2e-5)
        self.assertFalse(any(actual[key].requires_grad for key in ['H','Hc','U','root']))

    def test_refresh_uses_current_model_without_changing_training_rng_or_parameters(self):
        reward = freeze(Reward(self.cfg['dim'],16))
        a,initial = self.refresher(reward,'refresh_current')
        b,_ = self.refresher(reward,'refresh_original')
        torch.testing.assert_close(a(1,self.original,initial)['H'],b(1,self.original,initial)['H'])
        current = copy.deepcopy(self.original)
        current.train()
        for parameter in current.parameters():
            parameter.requires_grad_(True)
        with torch.no_grad():
            current.net[-1].bias.add_(5)
        rng,model_hash,reward_hash = torch.get_rng_state().clone(),fingerprint(current),fingerprint(reward)
        changed = a(2,current,initial)
        control = b(2,current,initial)
        self.assertGreater((changed['H']-control['H']).abs().max().item(),1e-6)
        torch.testing.assert_close(torch.get_rng_state(),rng)
        self.assertTrue(current.training)
        self.assertTrue(all(parameter.requires_grad for parameter in current.parameters()))
        self.assertEqual(fingerprint(current),model_hash)
        self.assertEqual(fingerprint(reward),reward_hash)
        self.assertTrue(all(parameter.grad is None for parameter in current.parameters()))

    def test_broad_support_keeps_heldout_contexts_and_relabels_noisy_features(self):
        broader = broad_world(self.world,128,.5)
        self.assertEqual(len(broader.contexts['train']),128)
        for split in ['val','test']:
            self.assertIs(broader.contexts[split],self.world.contexts[split])
        c,a,b,y,p = broader.pairs('train',128)
        torch.testing.assert_close(p,(self.world.utility(a,c)-self.world.utility(b,c)).sigmoid())
        self.assertEqual(self.world.cfg['item_noise'],self.cfg['item_noise'])
        self.assertEqual(broader.cfg['item_noise'],.5)

    def test_student_only_geometry_does_not_use_teacher_anchors(self):
        reward = freeze(Reward(self.cfg['dim'],16))
        _,initial = self.refresher(reward,'refresh_current')
        geometries = []
        for anchors in [self.anchors,1000+self.anchors]:
            refresh = GeometryRefresh(reward,self.original,anchors,self.c,self.cfg,
                'refresh_current',1,initial,student_only=True)
            geometries.append(refresh(1,self.original,initial))
        torch.testing.assert_close(geometries[0]['H'],geometries[1]['H'])

    def test_quality_excess_risk_is_zero_for_true_reward(self):
        data = generated_pairs(self.world,self.anchors,self.c,123)
        stats = quality(OracleReward(self.world.A),data)
        self.assertLess(abs(stats['expected_excess_nll']),1e-6)
        self.assertLess(stats['probability_rmse'],1e-6)

    def test_noop_refresh_preserves_original_adaptation_and_frozen_reference(self):
        reward = freeze(Reward(self.cfg['dim'],16))
        _,initial = self.refresher(reward,'refresh_current')
        before = fingerprint(self.original)
        with tempfile.TemporaryDirectory() as directory:
            outputs = []
            for i,refresh in enumerate([None,lambda step,model,geometry:geometry]):
                path = Path(directory)/str(i)
                (path/'checkpoints').mkdir(parents=True)
                model,_ = adapt(self.world,self.original,self.anchors,initial,self.cfg,
                    {'name':'test','geometry':'preference','lambda':.1},path,
                    lambda *args,**kwargs:None,refresh=refresh)
                outputs.append(fingerprint(model))
            self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(fingerprint(self.original),before)


if __name__=='__main__':
    unittest.main()
