import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from synthetic.highdim import MemoryBoundWorld
from synthetic.focused import OracleReward
from synthetic.models import Denoiser, freeze
from synthetic.run import fingerprint
from synthetic.style_reward_rank import corrupted_matrix, world_config, fit_generator, Pause, ExperimentSeed, trajectory, worlds
from synthetic.transport import reward_gradients


class Limit:
    def __init__(self, stop=None):
        self.n, self.stop = 0, stop

    def check(self):
        self.n += 1
        if self.n == self.stop:
            raise Pause('test interruption')


class StyleRewardRankTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = json.loads(Path('configs/cloud_64d_continue.json').read_text())['base_config']
        self.cfg.update(dim=12,rank=2,k=2,train_contexts=8,val_contexts=4,test_contexts=4,catalog_size=8,
                        teacher_hidden=16,student_hidden=16,teacher_steps=4,student_steps=4,
                        pretrain_batch=8,sample_steps=2,anchors=8,teacher_bank=8,eval_samples=8)

    def test_style_support_and_metrics(self):
        for n in [3,8,16,32]:
            world = MemoryBoundWorld(world_config(self.cfg,0,n,2))
            self.assertEqual(len(world.styles),n)
            c = world.contexts['val']
            result = world.stats(world.sample(c,'student',64),c)
            self.assertEqual(len(result['style_frequencies']),n)
            self.assertAlmostEqual(sum(result['style_frequencies']),1.)
            torch.testing.assert_close(world.styles@world.U,torch.zeros(n,2),atol=1e-6,rtol=0)

    def test_noise_energy_coupling_and_gradient(self):
        a = MemoryBoundWorld(self.cfg).A
        torch.testing.assert_close(corrupted_matrix(a,0,0),a,rtol=0,atol=0)
        perturbations = []
        for sigma in [.1,.25,.5,1]:
            matrix = corrupted_matrix(a,sigma,0)
            torch.testing.assert_close(matrix.norm(),a.norm())
            b = (matrix*torch.tensor(1+sigma*sigma).sqrt()-a)/sigma
            perturbations.append(b)
            self.assertLess(abs((b*a).sum().item()),1e-6)
            c,x = torch.randn(3,12),torch.randn(3,4,12)
            actual = reward_gradients(OracleReward(matrix),x,c)
            torch.testing.assert_close(actual,(c@matrix)[:,None].expand_as(x))
        for b in perturbations[1:]:
            torch.testing.assert_close(b,perturbations[0],atol=1e-6,rtol=1e-5)

    def test_generator_interruption_replays_exactly(self):
        world = MemoryBoundWorld(self.cfg)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected = fit_generator(world,self.cfg,'student',root/'full',Limit())
            with self.assertRaises(Pause):
                fit_generator(world,self.cfg,'student',root/'resumed',Limit(stop=3))
            actual = fit_generator(world,self.cfg,'student',root/'resumed',Limit())
            self.assertEqual(fingerprint(actual),fingerprint(expected))

    def test_adaptation_resume_replays_both_methods(self):
        cfg = self.cfg
        world = MemoryBoundWorld(cfg)
        torch.manual_seed(80)
        original = freeze(Denoiser(cfg['dim'],cfg['student_hidden'],cfg['student_depth']))
        teacher = copy.deepcopy(original)
        with torch.no_grad():
            next(teacher.parameters()).add_(.01)
        reward = OracleReward(world.A)
        plan = dict(validation_samples=8,eval_projections=8,adapt_steps=4,checkpoint_every=1,save_outputs=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            s = ExperimentSeed(world,teacher,original,reward,cfg,plan,root)
            folder = root/'condition'
            folder.mkdir()
            s.condition(reward,folder)
            for method in ['preference','projected_isotropic']:
                spec = dict(method=method,lr=.0003,**{'lambda':.1})
                full,resumed = root/(method+'full'),root/(method+'resumed')
                expected = trajectory(s,spec,full,Limit())
                with self.assertRaises(Pause):
                    trajectory(s,spec,resumed,Limit(stop=3))
                actual = trajectory(s,spec,resumed,Limit())
                self.assertEqual(actual['test'],expected['test'])
                a,b = torch.load(full/'model.pt'),torch.load(resumed/'model.pt')
                for key in a:
                    torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_declared_design(self):
        plan = json.loads(Path('configs/style_reward_rank64.json').read_text())
        base = json.loads(Path(plan['base_config_file']).read_text())['base_config']
        self.assertEqual(len(worlds(plan,base)),7)
        self.assertEqual((len(worlds(plan,base))+len(plan['noise_levels']))*4*2*19,1824)


if __name__ == '__main__':
    unittest.main()
