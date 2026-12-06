import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from distillation.config import Config, protocol


class DenseBenchmarkConfigTests(unittest.TestCase):
    def test_benchmark_and_protocol_bind_unequal_counts(self):
        cfg = Config(teacher_samples=64, student_anchors_per_prompt=128,
                     student_batch=8, accumulation_steps=4)
        self.assertEqual((cfg.teacher_samples, cfg.student_anchors_per_prompt), (64, 128))
        self.assertEqual((cfg.student_batch, cfg.accumulation_steps), (8, 4))
        self.assertNotEqual(protocol(cfg, ['prompt']), protocol(replace(cfg, student_anchors_per_prompt=64), ['prompt']))
        self.assertNotIn('student_anchors_per_prompt', protocol(Config(), ['prompt']))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            for count in (0, -1, 1.5, True):
                path.write_text(json.dumps(replace(cfg, student_anchors_per_prompt=count).to_dict()))
                with self.assertRaises(ValueError):
                    Config.load(path)

