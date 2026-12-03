import json
from pathlib import Path
import tempfile
import unittest

from distillation.compare_evaluations import compare_evaluations
from distillation.config import write_json
from distillation.matched_evaluation import digest


class CompareEvaluationsTests(unittest.TestCase):
    def fixture(self, root):
        source = root/'inputs'
        (source/'data').mkdir(parents=True)
        files = ('data/comparisons.jsonl', 'geometry.pt', 'comparison-features.pt', 'train-prompts.jsonl')
        for name in files:
            (source/name).write_text(name)
        contract = {
            'source': str(source), 'heldout_prompts': 2, 'samples_per_prompt': 2,
            'generation': {'student_resolution': 256, 'student_steps': 10, 'precision': 'fp32',
                           'student_guidance': 7.5, 'strict_numerics': True},
            'numerical_policy_version': 1, 'sampler': 'DDIM-eta0',
            'noise_seed_namespace': 'heldout-evaluation', 'noise_generation': 'CPU float32',
            'vae_precision': 'float32', 'transport_epsilon': .05,
            'scorer': {'pickscore_revision': 'a'*40}, 'preprocess': 'same-scorer-preprocess',
            'evaluation_implementation': 'distillation.experiment.evaluate',
            'source_sha256': {str(source/name): digest(source/name) for name in files}}
        current, previous = root/'dpo'/'matched-evaluation', root/'ot'
        for index, path in enumerate((current, previous)):
            path.mkdir(parents=True)
            write_json(path/'status.json', {'status': 'complete'})
            write_json(path/'evaluation-report.json', {'heldout_prompts': 2, 'samples_per_prompt': 2})
            write_json(path/'evaluation-contract.json', contract)
            rows = [{'prompt_id': i, 'samples': [
                {'seed': 100+i*2+j, 'original_pickscore': 10., 'adapted_pickscore': 11.+index*.2+i}
                for j in range(2)]} for i in range(2)]
            (path/'evaluation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return current, previous, source

    def test_shared_geometry_inputs_pair_methods_and_accept_dpo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            current, previous, source = self.fixture(Path(tmp))
            result = compare_evaluations(current.parent, previous)
            self.assertEqual(result['status'], 'complete')
            self.assertAlmostEqual(result['adapted_pickscore_difference_current_minus_source']['mean'], -.2)
            self.assertTrue(result['original_scores_within_tolerance'])
            self.assertEqual(result['shared_frozen_sha256']['geometry.pt'], digest(source/'geometry.pt'))

    def test_different_source_paths_and_training_settings_are_allowed_with_same_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            current, previous, source = self.fixture(Path(tmp))
            old = json.loads((previous/'evaluation-contract.json').read_text())
            new_source = Path(tmp)/'ot-variant'
            hashes = {}
            for filename, expected in old['source_sha256'].items():
                target = new_source/Path(filename).relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(Path(filename).read_bytes())
                hashes[str(target)] = expected
            training_config = new_source/'train-config.json'
            write_json(training_config, {'preservation_weight': .001})
            hashes[str(training_config)] = digest(training_config)
            old.update(source=str(new_source), source_sha256=hashes)
            write_json(previous/'evaluation-contract.json', old)
            self.assertEqual(compare_evaluations(current, previous)['status'], 'complete')

    def test_rejects_mismatched_contracts_counts_geometry_seeds_and_baseline(self):
        for change in ('resolution', 'scorer', 'samples', 'geometry', 'seed', 'baseline', 'incomplete'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                current, previous, source = self.fixture(Path(tmp))
                contract = json.loads((current/'evaluation-contract.json').read_text())
                if change == 'resolution':
                    contract['generation']['student_resolution'] = 512
                elif change == 'scorer':
                    contract['scorer']['pickscore_revision'] = 'b'*40
                elif change == 'samples':
                    contract['samples_per_prompt'] = 4
                elif change == 'geometry':
                    (source/'geometry.pt').write_text('changed matrix')
                elif change == 'incomplete':
                    write_json(current/'status.json', {'status': 'running'})
                elif change in ('seed', 'baseline'):
                    rows = [json.loads(line) for line in (current/'evaluation.jsonl').read_text().splitlines()]
                    key = 'seed' if change == 'seed' else 'original_pickscore'
                    rows[0]['samples'][0][key] += 1
                    (current/'evaluation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                write_json(current/'evaluation-contract.json', contract)
                with self.assertRaises(ValueError):
                    compare_evaluations(current, previous)

    def test_rejects_self_comparison_and_invalid_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            current, previous, _ = self.fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'different'):
                compare_evaluations(current, current)
            for tolerance in (float('nan'), -1.):
                with self.assertRaisesRegex(ValueError, 'tolerance'):
                    compare_evaluations(current, previous, tolerance)


if __name__ == '__main__':
    unittest.main()
