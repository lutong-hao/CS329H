"""CPU checks of coverage, old RNG behavior, resume and real AMP retry replay."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from distillation.config import Config, protocol
from distillation.precision import scaled_optimizer_update
from distillation.prompt_sampling import PromptSampler


class PromptSamplingTests(unittest.TestCase):
    def test_complete_epoch_is_a_permutation_and_next_epoch_reshuffles(self):
        sampler = PromptSampler(23, 329, 'shuffled_epochs')
        first = [sampler.draw(i) for i in range(23)]
        second = [sampler.draw(i) for i in range(23, 46)]
        self.assertEqual(sorted(first), list(range(23)))
        self.assertEqual(sorted(second), list(range(23)))
        self.assertNotEqual(first, second)
        replay = PromptSampler(23, 329, 'shuffled_epochs')
        self.assertEqual([replay.draw(i) for i in range(46)], first + second)
        # Replaying an earlier epoch after crossing its boundary is harmless.
        self.assertEqual(sampler.draw(7), first[7])
        self.assertEqual(sampler.draw(30), second[7])

    def test_shuffle_does_not_consume_teacher_or_global_rng(self):
        sampler = PromptSampler(13, 329, 'shuffled_epochs')
        teacher_rng = torch.Generator().manual_seed(14)
        before = teacher_rng.get_state().clone()
        global_before = torch.get_rng_state().clone()
        [sampler.draw(i, teacher_rng) for i in range(40)]
        self.assertTrue(torch.equal(before, teacher_rng.get_state()))
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))

    def test_replacement_policy_preserves_interleaved_legacy_rng_exactly(self):
        sampler = PromptSampler(17, 329)
        actual_rng = torch.Generator().manual_seed(329)
        old_rng = torch.Generator().manual_seed(329)
        for draw in range(73):
            expected = int(torch.randint(17, (1,), generator=old_rng))
            actual = sampler.draw(draw, actual_rng)
            self.assertEqual(actual, expected)
            # Real training shares this generator with teacher-bank selection.
            self.assertEqual(torch.randperm(4, generator=actual_rng).tolist(),
                             torch.randperm(4, generator=old_rng).tolist())
        self.assertTrue(torch.equal(actual_rng.get_state(), old_rng.get_state()))

    def test_chunked_resume_matches_uninterrupted_prompts_and_teacher_choices(self):
        def rows(sampler, rng, begin, end):
            return [(sampler.draw(i, rng), torch.randperm(4, generator=rng)[:2].tolist())
                    for i in range(begin, end)]
        for policy in ('with_replacement', 'shuffled_epochs'):
            with self.subTest(policy=policy):
                whole = rows(PromptSampler(23, 329, policy), torch.Generator().manual_seed(329), 0, 84)
                first_sampler = PromptSampler(23, 329, policy)
                first_rng = torch.Generator().manual_seed(329)
                first = rows(first_sampler, first_rng, 0, 51)
                metadata = first_sampler.checkpoint_metadata(completed_updates=17, accumulation_steps=3)
                resumed = PromptSampler(23, 329, policy)
                self.assertTrue(resumed.validate_checkpoint(metadata, 17, 3))
                resumed_rng = torch.Generator(); resumed_rng.set_state(first_rng.get_state())
                suffix = rows(resumed, resumed_rng, metadata['next_draw'], 84)
                self.assertEqual(whole, first + suffix)
                if policy == 'shuffled_epochs':
                    self.assertEqual(metadata['next_epoch'], 2)
                    self.assertEqual(metadata['next_epoch_offset'], 5)

    def test_checkpoint_requires_new_policy_metadata_and_rejects_tampered_position(self):
        legacy = PromptSampler(10, 329)
        self.assertFalse(legacy.validate_checkpoint(None, 9, 4))
        shuffled = PromptSampler(10, 329, 'shuffled_epochs')
        with self.assertRaisesRegex(ValueError, 'requires saved'):
            shuffled.validate_checkpoint(None, 9, 4)
        correct = shuffled.checkpoint_metadata(9, 4)
        for key, replacement in (('next_draw', 35), ('seed', 2), ('population', 11),
                                 ('policy', 'with_replacement'), ('scheme', 'changed')):
            with self.subTest(key=key):
                tampered = {**correct, key: replacement}
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    shuffled.validate_checkpoint(tampered, 9, 4)
        log = shuffled.update_metadata(2, 4)
        self.assertEqual(log, dict(policy='shuffled_epochs', draw_start=8, draw_stop_exclusive=12,
                                  epoch_start=0, epoch_last_draw=1, next_epoch=1, next_epoch_offset=2))

    def test_real_amp_retry_repeats_complete_cross_epoch_effective_batch(self):
        for policy in ('with_replacement', 'shuffled_epochs'):
            with self.subTest(policy=policy):
                sampler = PromptSampler(5, 329, policy)
                rng = torch.Generator().manual_seed(329)
                parameter = torch.nn.Parameter(torch.tensor([2.]))
                optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=0.)
                scaler = torch.amp.GradScaler('cpu', init_scale=8.)
                attempts = []
                def backward():
                    chosen = []
                    # Update index1, accumulation4: draws4..7 cross the epoch.
                    for micro in range(4):
                        chosen.append((sampler.draw(4 + micro, rng),
                                       torch.randperm(4, generator=rng)[:2].tolist()))
                    attempts.append(chosen)
                    scaler.scale(parameter.square().sum()).backward()
                    if len(attempts) == 1:
                        parameter.grad.fill_(float('inf'))
                    return chosen
                selected, norm = scaled_optimizer_update(backward, [parameter], optimizer, scaler, rng, 1.)
                self.assertEqual(len(attempts), 2)
                self.assertEqual(attempts[0], attempts[1])
                self.assertEqual(selected, attempts[1])
                self.assertTrue(torch.isfinite(norm))
                self.assertEqual(int(optimizer.state[parameter]['step']), 1)

    def test_config_defaults_preserve_old_geometry_and_reject_unknown_policy(self):
        default = Config()
        legacy = default.to_dict(); legacy.pop('prompt_sampling')
        self.assertEqual(Config(**legacy).prompt_sampling, 'with_replacement')
        shuffled = replace(default, prompt_sampling='shuffled_epochs')
        self.assertEqual(protocol(default, ['test']), protocol(shuffled, ['test']))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.json'
            path.write_text(json.dumps(shuffled.to_dict()))
            self.assertEqual(Config.load(path).prompt_sampling, 'shuffled_epochs')
            path.write_text(json.dumps({**shuffled.to_dict(), 'prompt_sampling': 'unknown'}))
            with self.assertRaisesRegex(ValueError, 'prompt_sampling'):
                Config.load(path)

    def test_invalid_dimensions_and_indices_fail_before_rng_consumption(self):
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                PromptSampler(count, 329)
        sampler = PromptSampler(4, 329, 'shuffled_epochs')
        for draw in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                sampler.draw(draw)
        with self.assertRaises(ValueError):
            sampler.checkpoint_metadata(1, 0)
        with self.assertRaises(ValueError):
            PromptSampler(4, 329).draw(0)


if __name__ == '__main__':
    unittest.main()
