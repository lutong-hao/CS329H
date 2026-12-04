"""Independent sampling/statistics checks for the read-only DPO probe."""
import copy
import math
from types import SimpleNamespace
import unittest

import torch

from distillation import dpo
from distillation.dpo_probe import make_plan, spread_indices, summarize
from distillation.prompt_sampling import PromptSampler


class DPOProbeReviewTests(unittest.TestCase):
    def fixture(self):
        counts = [6, 7, 8, 6, 7, 8]
        rows, prefs = [], []
        scores = torch.full((6, 8), float('nan'))  # Padding must never be sampled.
        for pid, count in enumerate(counts):
            scores[pid, :count] = torch.arange(count).float() / 3 + pid
            row = dict(prompt_id=pid, split='train' if pid < 4 else 'heldout',
                       prompt=f'prompt {pid}', images=[f'{pid}/{i}.png' for i in range(count)],
                       image_sha256=[f'image-{pid}-{i}' for i in range(count)])
            rows.append(row)
            if pid < 4:
                pairs, _ = dpo.bank_cover_indices(scores[pid, :count].tolist(), seed=329, prompt_id=pid)
                for pair_index, indices in enumerate(pairs):
                    values = scores[pid, indices].tolist()
                    prefs.append(dict(prompt_id=pid, pair_index=pair_index, image_indices=indices,
                                      scores=values, winner=dpo.preference_winner(values),
                                      image_sha256=[row['image_sha256'][i] for i in indices]))
        return rows, prefs, scores, SimpleNamespace(seed=329, prompt_sampling='shuffled_epochs')

    def test_predeclared_train_and_development_plan_uses_real_images(self):
        rows, prefs, scores, cfg = self.fixture()
        original_rows, original_prefs = copy.deepcopy(rows), copy.deepcopy(prefs)
        options = dict(train_prompts=2, dev_prompts=2, pairs_per_prompt=2, draws=8, seed=41)
        plan = make_plan(rows, prefs, scores, cfg, **options)
        self.assertEqual(plan, make_plan(rows, prefs, scores, cfg, **options))
        self.assertEqual(len(plan), 8)
        sampler = PromptSampler(4, cfg.seed, cfg.prompt_sampling)
        expected_train = {sampler.draw(i) for i in spread_indices(4, 2)}
        self.assertEqual({p['prompt_id'] for p in plan if p['split'] == 'train'}, expected_train)
        self.assertEqual({p['prompt_id'] for p in plan if p['split'] == 'development'}, {4, 5})
        self.assertEqual(len({seed for p in plan for seed in p['draw_seeds']}), 8 * 8)
        for item in plan:
            row = rows[item['prompt_id']]
            self.assertTrue(all(i < len(row['images']) for i in item['image_indices']))
            self.assertTrue(all(math.isfinite(x) for x in item['scores']))
            self.assertEqual(item['winner'], int(item['scores'][1] > item['scores'][0]))
            self.assertEqual(item['image_sha256'], [row['image_sha256'][i] for i in item['image_indices']])
            self.assertEqual(len(item['draw_seeds']), 8)
        self.assertEqual(rows, original_rows)
        self.assertEqual(prefs, original_prefs)

    def test_bad_labels_and_development_preferences_cannot_enter_training_plan(self):
        rows, prefs, scores, cfg = self.fixture()
        wrong = copy.deepcopy(prefs)
        for pref in wrong:
            pref['winner'] = 1 - pref['winner']
        with self.assertRaisesRegex(ValueError, 'label/score'):
            make_plan(rows, wrong, scores, cfg, train_prompts=2, pairs_per_prompt=2)
        leaked = copy.deepcopy(prefs)
        leaked.append(dict(prompt_id=4, pair_index=0, image_indices=[0, 1],
                           image_sha256=rows[4]['image_sha256'][:2], scores=[0., 1.], winner=1))
        with self.assertRaisesRegex(ValueError, 'training-only'):
            make_plan(rows, leaked, scores, cfg, train_prompts=2, pairs_per_prompt=2)

    @staticmethod
    def records(pid, pair, logits):
        return [dict(split='train', prompt_id=pid, pair_index=pair, draw=j,
                     timestep=j * 100 + 50, score_margin=.5, logit=value,
                     loss=max(-value, 0) + math.log1p(math.exp(-abs(value))),
                     implicit_accuracy=float(value > 0) + .5 * float(value == 0),
                     relative_mse_margin=-value / 2500)
                for j, value in enumerate(logits)]

    def test_mc_summary_preserves_jensen_gap_and_equal_prompt_weighting(self):
        records = self.records(0, 0, [2., -1.]) + self.records(0, 1, [0., 0.]) + self.records(1, 0, [-2., -2.])
        result = summarize(records)
        pair = result['pairs'][0]
        self.assertAlmostEqual(pair['mean_logit'], .5)
        self.assertAlmostEqual(pair['mean_draw_accuracy'], .5)
        self.assertAlmostEqual(pair['mc_preference_accuracy'], 1.)
        expected_mean_loss = (math.log1p(math.exp(-2)) + math.log1p(math.exp(1))) / 2
        self.assertAlmostEqual(pair['mean_draw_loss'], expected_mean_loss)
        self.assertAlmostEqual(pair['loss_of_mean_logit'], math.log1p(math.exp(-.5)))
        self.assertGreater(pair['jensen_gap'], 0)
        split = result['splits']['train']
        self.assertAlmostEqual(split['mean_logit'], -.875)
        self.assertAlmostEqual(split['mean_draw_accuracy'], .25)
        self.assertAlmostEqual(split['mc_preference_accuracy'], .375)
        expected_prompt_loss = (((expected_mean_loss + math.log(2)) / 2) + math.log1p(math.exp(2))) / 2
        self.assertAlmostEqual(split['mean_draw_loss'], expected_prompt_loss)
        self.assertNotIn('standard_error', str(result))
        self.assertNotIn('ci95', str(result))

    def test_alternating_strata_treat_tie_as_distinct_from_negative_sign(self):
        result = summarize(self.records(0, 0, [0., -1.]))
        self.assertFalse(result['pairs'][0]['alternating_strata_sign_agreement'])
        result = summarize(self.records(0, 0, [0., 0.]))
        self.assertTrue(result['pairs'][0]['alternating_strata_sign_agreement'])
        self.assertEqual(result['pairs'][0]['mc_preference_accuracy'], .5)

    def test_duplicate_draw_is_rejected(self):
        records = self.records(0, 0, [1., -1.])
        with self.assertRaisesRegex(ValueError, 'Duplicate pair draw'):
            summarize(records + [records[0]])


if __name__ == '__main__':
    unittest.main()
