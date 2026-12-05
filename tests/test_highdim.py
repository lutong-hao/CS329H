import json
from pathlib import Path
import unittest

import torch

from synthetic.highdim import MemoryBoundWorld
from synthetic.world import World


class HighDimTests(unittest.TestCase):
    def test_memory_bounded_metrics_match_explicit_projected_distances(self):
        cfg = json.loads(Path('configs/cloud_128d.json').read_text())['base_config']
        cfg.update(train_contexts=4, val_contexts=4, test_contexts=4)
        torch.set_num_threads(2)
        for dim, rank in [(8, 2), (128, 8)]:
            world = MemoryBoundWorld(dict(cfg, dim=dim, rank=rank, k=rank))
            c = world.contexts['val']
            torch.manual_seed(812)
            for x in [world.sample(c, 'student', 16), torch.randn(4, 16, dim) * 3]:
                efficient = world.stats(x, c)
                reference = World.stats(world, x, c)
                for key in reference:
                    torch.testing.assert_close(torch.tensor(efficient[key]), torch.tensor(reference[key]), rtol=2e-5, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
