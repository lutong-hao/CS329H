import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from distillation.config import Config, fingerprint, protocol, write_json
from distillation.matched_evaluation import compare_records, digest, validate_inputs
from distillation.experiment import evaluate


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

    def fixture(self, root, **schedule):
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
                     student_resolution=256, **(schedule or {'student_steps': 10}))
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

    def test_geometry_only_source_needs_no_training_or_previous_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            (source/'train-config.json').rename(source/'resolved-config.json')
            write_json(source/'request.json', {'eval_samples': 4})
            self.assertFalse((source/'evaluation.jsonl').exists())
            _, samples, contract = validate_inputs(source, adapter)
            self.assertEqual(samples, 4)
            self.assertEqual(contract['samples_per_prompt'], 4)

    def test_checkpoint_selects_adapter_gate_on_shared_twenty_step_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp), student_steps=20, gradient_steps=4, lora_active_steps=4)
            cfg, _, contract = validate_inputs(source, adapter)
            self.assertEqual(cfg.lora_active_steps, 4)
            self.assertEqual(contract['adapter_active_step_indices'], [16, 17, 18, 19])
            saved = cfg.to_dict()
            write_json(adapter / 'config.json', dict(saved, student_steps=10))
            with self.assertRaisesRegex(ValueError, 'denoising schedules'):
                validate_inputs(source, adapter)
            del saved['lora_active_steps']
            write_json(adapter / 'config.json', saved)
            baseline, _, contract = validate_inputs(source, adapter)
            self.assertEqual(baseline.student_steps, 20)
            self.assertIsNone(baseline.lora_active_steps)
            self.assertNotIn('adapter_active_step_indices', contract)

    def test_variable_targets_require_manifest_and_geometry_count_agreement(self):
        for change in (None, 'missing', 'train_counts', 'heldout_counts'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                source, adapter = self.fixture(Path(tmp))
                manifest = source / 'data/comparisons.jsonl'
                comparisons = [json.loads(line) for line in manifest.read_text().splitlines()]
                for i, row in enumerate(comparisons):
                    row['images'] = [f'{i}-{j}.jpg' for j in range(2+i%2)]
                manifest.write_text(''.join(json.dumps(row)+'\n' for row in comparisons))
                cfg = Config.load(source / 'train-config.json')
                cfg.variable_teacher_samples = True
                cfg.geometry_anchors = 'balanced_fill'
                cfg.teacher_samples = cfg.teacher_batch = 4
                cfg.ot_sample_policy = 'match_teacher'
                cfg.comparison_manifest_sha256 = digest(manifest)
                write_json(source / 'train-config.json', cfg.to_dict())
                write_json(adapter / 'config.json', cfg.to_dict())
                features = torch.arange(32).reshape(4, 4, 2).float()
                counts = torch.tensor([2, 3, 2, 3])
                bank = dict(features=features, teacher_counts=counts.clone(),
                            train_mask=torch.tensor([True, True, False, False]))
                geometry = dict(protocol_hash=fingerprint(protocol(cfg, ['prompt 0', 'prompt 1'])),
                                teacher_features=features[:2], teacher_counts=counts[:2].clone())
                if change == 'missing':
                    del bank['teacher_counts']
                elif change == 'train_counts':
                    geometry['teacher_counts'][0] = 3
                elif change == 'heldout_counts':
                    bank['teacher_counts'][2] = 3
                torch.save(bank, source / 'comparison-features.pt')
                torch.save(geometry, source / 'geometry.pt')
                write_json(source / 'geometry-integrity.json', dict(
                    protocol_hash=geometry['protocol_hash'], sha256={name: digest(source / name)
                        for name in ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')}))
                if change:
                    with self.assertRaisesRegex(ValueError, 'count'):
                        validate_inputs(source, adapter)
                else:
                    _, _, contract = validate_inputs(source, adapter)
                    self.assertEqual(contract['teacher_sample_counts'], [2, 3, 2, 3])

    def test_dpo_receipt_binds_export_to_training_config_and_geometry(self):
        for change in (None, 'weights', 'config', 'fingerprint', 'geometry', 'step'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                source, adapter = self.fixture(Path(tmp))
                config = json.loads((adapter/'config.json').read_text())
                record = {'config': config, 'source_files': {'geometry.pt': digest(source/'geometry.pt')}}
                write_json(adapter.parent/'dpo-config.json', record)
                receipt = {'training_fingerprint': fingerprint(record), 'step': config['updates'],
                           'adapter_sha256': digest(adapter/'pytorch_lora_weights.safetensors')}
                if change == 'weights':
                    (adapter/'pytorch_lora_weights.safetensors').write_bytes(b'changed weights')
                elif change == 'config':
                    write_json(adapter/'config.json', dict(config, updates=config['updates']+1))
                elif change == 'fingerprint':
                    receipt['training_fingerprint'] = 'wrong'
                elif change == 'step':
                    receipt['step'] += 1
                elif change == 'geometry':
                    record['source_files']['geometry.pt'] = 'wrong'
                    write_json(adapter.parent/'dpo-config.json', record)
                    receipt['training_fingerprint'] = fingerprint(record)
                write_json(adapter/'dpo-checkpoint.json', receipt)
                if change is not None:
                    with self.assertRaisesRegex(ValueError, 'DPO checkpoint'):
                        validate_inputs(source, adapter)
                else:
                    _, _, contract = validate_inputs(source, adapter)
                    self.assertTrue(contract['dpo_training_receipt_verified'])
                    self.assertIn(str((adapter/'dpo-checkpoint.json').resolve()), contract['source_sha256'])

    def dpo_checkpoint_fixture(self, root, *, schema=2, step=200):
        source, adapter = self.fixture(root)
        destination = adapter.with_name(f'checkpoint-{step:06d}')
        adapter.rename(destination)
        adapter = destination
        config = json.loads((adapter/'config.json').read_text())
        config['updates'] = 625
        write_json(adapter/'config.json', config)
        record = {'schema_version': schema, 'config': config,
                  'source_files': {'geometry.pt': digest(source/'geometry.pt')}}
        write_json(adapter.parent/'dpo-config.json', record)
        (adapter/'training-state.pt').write_bytes(b'CPU receipt fixture: optimizer/RNG state')
        write_json(adapter/'checkpoint-integrity.json', {
            'step': step, 'geometry_sha256': digest(source/'geometry.pt'),
            'sha256': {name: digest(adapter/name) for name in (
                'config.json', 'training-state.pt', 'pytorch_lora_weights.safetensors')}})
        write_json(adapter/'dpo-checkpoint.json', {
            'training_fingerprint': fingerprint(record), 'step': step,
            'adapter_sha256': digest(adapter/'pytorch_lora_weights.safetensors'),
            'training_state_sha256': digest(adapter/'training-state.pt')})
        return source, adapter

    def test_verified_dpo_checkpoint_can_use_last_two_steps_or_its_native_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.dpo_checkpoint_fixture(Path(tmp))
            cfg = Config.load(source / 'train-config.json')
            cfg.gradient_steps = cfg.lora_active_steps = 2
            write_json(source / 'train-config.json', cfg.to_dict())
            with self.assertRaisesRegex(ValueError, 'verified DPO weights and frozen source geometry'):
                validate_inputs(source, adapter, match_source_lora_schedule=True)
            write_json(source / 'geometry-integrity.json', {
                'sha256': {name: digest(source / name) for name in
                           ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')}})
            native, _, native_contract = validate_inputs(source, adapter)
            matched, _, matched_contract = validate_inputs(source, adapter, match_source_lora_schedule=True)
            self.assertIsNone(native.lora_active_steps)
            self.assertNotIn('adapter_schedule_policy', native_contract)
            self.assertEqual((matched.student_steps, matched.lora_active_steps), (10, 2))
            self.assertEqual(matched_contract['adapter_active_step_indices'], [8, 9])
            self.assertEqual(matched_contract['adapter_schedule_policy'], 'frozen_source')

    def test_periodic_dpo_checkpoints_use_same_matched_evaluation_contract(self):
        for schema in (2, 3):
            for step in (200, 400, 600, 625):
                with self.subTest(schema=schema, step=step), tempfile.TemporaryDirectory() as tmp:
                    source, adapter = self.dpo_checkpoint_fixture(Path(tmp), schema=schema, step=step)
                    if schema == 2 and step == 200:
                        # Earlier resumable exports signed state without a
                        # duplicate step field in the common byte receipt.
                        common = json.loads((adapter/'checkpoint-integrity.json').read_text())
                        del common['step']
                        write_json(adapter/'checkpoint-integrity.json', common)
                    cfg, samples, contract = validate_inputs(source, adapter)
                    self.assertEqual(cfg.student_resolution, 256)
                    self.assertEqual(samples, 2)
                    self.assertTrue(contract['dpo_training_receipt_verified'])
                    self.assertTrue(contract['checkpoint_integrity_receipt_verified'])
                    self.assertIn(str((adapter/'training-state.pt').resolve()), contract['source_sha256'])

    def test_periodic_dpo_checkpoints_reject_invalid_step_or_unverified_state(self):
        for change in ('zero', 'beyond_budget', 'bool', 'directory', 'common_step',
                       'missing_receipt', 'missing_state_hash', 'state_hash', 'legacy', 'schema'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                source, adapter = self.dpo_checkpoint_fixture(Path(tmp), schema=3)
                saved = json.loads((adapter/'dpo-checkpoint.json').read_text())
                if change in ('zero', 'beyond_budget', 'bool'):
                    saved['step'] = {'zero': 0, 'beyond_budget': 626, 'bool': True}[change]
                elif change == 'directory':
                    renamed = adapter.with_name('checkpoint-000201')
                    adapter.rename(renamed)
                    adapter = renamed
                elif change == 'common_step':
                    common = json.loads((adapter/'checkpoint-integrity.json').read_text())
                    common['step'] += 1
                    write_json(adapter/'checkpoint-integrity.json', common)
                elif change == 'missing_receipt':
                    (adapter/'checkpoint-integrity.json').unlink()
                elif change == 'missing_state_hash':
                    del saved['training_state_sha256']
                elif change == 'state_hash':
                    saved['training_state_sha256'] = 'wrong'
                elif change in ('legacy', 'schema'):
                    record_path = adapter.parent/'dpo-config.json'
                    record = json.loads(record_path.read_text())
                    record['schema_version'] = 1 if change == 'legacy' else 4
                    write_json(record_path, record)
                    saved['training_fingerprint'] = fingerprint(record)
                write_json(adapter/'dpo-checkpoint.json', saved)
                with self.assertRaisesRegex(ValueError, 'DPO checkpoint'):
                    validate_inputs(source, adapter)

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

    def test_receipt_detects_geometry_byte_change_even_with_valid_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            names = ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')
            write_json(source/'geometry-integrity.json', {'sha256': {name: digest(source/name) for name in names}})
            _, _, contract = validate_inputs(source, adapter)
            self.assertTrue(contract['geometry_integrity_receipt_verified'])
            self.assertFalse(contract['checkpoint_integrity_receipt_verified'])
            geometry = torch.load(source/'geometry.pt', weights_only=True)
            geometry['changed_matrix'] = torch.tensor([1.])
            torch.save(geometry, source/'geometry.pt')
            with self.assertRaisesRegex(ValueError, 'Frozen input'):
                validate_inputs(source, adapter)

    def test_balanced_evaluation_requires_receipt_instead_of_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, adapter = self.fixture(Path(tmp))
            cfg = Config.load(source/'train-config.json')
            cfg.geometry_anchors = 'balanced'
            write_json(source/'train-config.json', cfg.to_dict())
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                validate_inputs(source, adapter)
            geometry = torch.load(source/'geometry.pt', weights_only=True)
            geometry['protocol_hash'] = fingerprint(protocol(cfg, ['prompt 0', 'prompt 1']))
            torch.save(geometry, source/'geometry.pt')
            names = ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')
            write_json(source/'geometry-integrity.json', {'sha256': {name: digest(source/name) for name in names}})
            _, _, contract = validate_inputs(source, adapter)
            self.assertTrue(contract['geometry_integrity_receipt_verified'])

    def test_actual_evaluation_rejects_settings_outside_verified_contract(self):
        for change in ('samples', 'pickscore_revision', 'student_variant', 'epsilon'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                source, adapter = self.fixture(Path(tmp))
                cfg, samples, _ = validate_inputs(source, adapter)
                cfg.output = str(source)
                if change == 'samples':
                    samples = 4
                elif change == 'pickscore_revision':
                    cfg.pickscore_revision = 'd' * 40
                elif change == 'student_variant':
                    cfg.student_variant = 'fp16'
                else:
                    cfg.epsilon *= 2
                with self.assertRaisesRegex(ValueError, 'differs|differ'):
                    evaluate(cfg, samples, inputs=source, checkpoint=adapter)
                self.assertFalse((source/'evaluation-contract.json').exists())


if __name__ == '__main__':
    unittest.main()
