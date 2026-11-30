import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from distillation.config import Config, fingerprint, protocol, write_json
from distillation.matched_evaluation import compare_records, digest, validate_inputs


class MatchedEvaluationTests(unittest.TestCase):
    def scores(self):
        return [{'prompt_id': i, 'samples': [
            {'seed': 100+i, 'original_pickscore': 10., 'adapted_pickscore': 11.+i}]
                 } for i in (2, 3)]

    def test_pairing_uses_adapted_scores_and_reports_changed_base_numerics(self):
        old = self.scores()
        new = copy.deepcopy(old)
        for row in new:
            row['samples'][0]['adapted_pickscore'] += .25
        result = compare_records(new, old)
        self.assertEqual(result['adapted_pickscore_difference_current_minus_source']['mean'], .25)
        self.assertTrue(result['original_scores_within_tolerance'])
        new[0]['samples'][0]['original_pickscore'] += .1
        self.assertFalse(compare_records(new, old)['original_scores_within_tolerance'])

    def test_pairing_rejects_seed_order_duplicates_and_nonfinite_values(self):
        old = self.scores()
        for change in ('seed', 'prompt', 'duplicate', 'nonfinite'):
            new = copy.deepcopy(old)
            if change == 'seed': new[0]['samples'][0]['seed'] += 1
            if change == 'prompt': new.reverse()
            if change == 'duplicate': new[1]['prompt_id'] = new[0]['prompt_id']
            if change == 'nonfinite': new[0]['samples'][0]['adapted_pickscore'] = float('nan')
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_records(new, old)

    def fixture(self, root):
        source, adapter = root/'source', root/'adapter'
        (source/'data').mkdir(parents=True)
        adapter.mkdir()
        rows = [{'prompt_id': i, 'prompt': f'prompt {i}', 'prompt_key': f'prompt {i}',
                 'split': 'train' if i < 2 else 'heldout'} for i in range(4)]
        manifest = source/'data/comparisons.jsonl'
        manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        prompts = [r['prompt'] for r in rows[:2]]
        (source/'train-prompts.jsonl').write_text(''.join(json.dumps({'prompt': p})+'\n' for p in prompts))
        cfg = Config(teacher_source='cached_comparisons', comparison_manifest_sha256=digest(manifest),
                     student_revision='a'*40, pickscore_revision='b'*40, processor_revision='c'*40,
                     student_resolution=256, student_steps=10)
        write_json(source/'train-config.json', cfg.to_dict())
        write_json(source/'request.json', {'eval_samples': 2})
        features = torch.arange(16).reshape(4, 2, 2).float()
        torch.save({'protocol_hash': fingerprint(protocol(cfg, prompts)), 'teacher_features': features[:2]},
                   source/'geometry.pt')
        torch.save({'features': features, 'train_mask': torch.tensor([True, True, False, False])},
                   source/'comparison-features.pt')
        write_json(adapter/'config.json', cfg.to_dict())
        (adapter/'pytorch_lora_weights.safetensors').write_bytes(b'test metadata only; no GPU load')
        return source, adapter

    def test_validation_preserves_sampler_and_split_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            cfg, samples, contract = validate_inputs(source, adapter)
            self.assertEqual(samples, 2)
            self.assertEqual(contract['heldout_prompts'], 2)
            self.assertEqual((cfg.student_resolution, cfg.student_steps, cfg.student_guidance), (256, 10, 7.5))
            self.assertEqual(contract['noise_seed_namespace'], 'heldout-evaluation')
            self.assertEqual(contract['preprocess'], 'torch-bicubic-antialias-center-crop-float32-v1')

    def test_validation_rejects_model_or_manifest_or_feature_bank_mismatch(self):
        for change in ('model', 'training_split', 'manifest', 'feature_bank'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                source, adapter = self.fixture(Path(tmp))
                if change in ('model', 'training_split'):
                    path = adapter/'config.json'; cfg=json.loads(path.read_text())
                    cfg['student_revision' if change == 'model' else 'comparison_manifest_sha256']='d'*40
                    write_json(path,cfg)
                elif change == 'manifest':
                    with (source/'data/comparisons.jsonl').open('a') as f: f.write('\n')
                else:
                    path=source/'comparison-features.pt'
                    bank=torch.load(path, weights_only=True);bank['features'][0]+=1;torch.save(bank,path)
                with self.assertRaises(ValueError):validate_inputs(source,adapter)

    def test_checkpoint_detects_modified_heldout_bank_and_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            state = {'geometry_hash': digest(source/'geometry.pt'),
                     'adapter_sha256': digest(adapter/'pytorch_lora_weights.safetensors'),
                     'artifact_hashes': {'comparison-features.pt': digest(source/'comparison-features.pt')}}
            torch.save(state, adapter/'training-state.pt')
            validate_inputs(source, adapter)
            bank = torch.load(source/'comparison-features.pt', weights_only=True)
            bank['features'][3] += 1
            torch.save(bank, source/'comparison-features.pt')
            with self.assertRaisesRegex(ValueError, 'artifact hash'):
                validate_inputs(source, adapter)
            (adapter/'pytorch_lora_weights.safetensors').write_bytes(b'wrong exported adapter')
            with self.assertRaisesRegex(ValueError, 'adapter hash'):
                validate_inputs(source, adapter)

    def test_evaluation_rejects_changed_sampler_before_loading_models(self):
        from dataclasses import replace
        from unittest.mock import patch
        from distillation.experiment import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            cfg, _, _ = validate_inputs(source, adapter)
            with patch('distillation.models.StudentSampler', side_effect=AssertionError('Must reject before GPU load')):
                with self.assertRaisesRegex(ValueError, 'configuration differs'):
                    evaluate(replace(cfg, output=str(source), student_steps=11), 2, inputs=source, checkpoint=adapter)
                with self.assertRaisesRegex(ValueError, 'sample count differs'):
                    evaluate(replace(cfg, output=str(source)), 4, inputs=source, checkpoint=adapter)


if __name__ == '__main__':
    unittest.main()
