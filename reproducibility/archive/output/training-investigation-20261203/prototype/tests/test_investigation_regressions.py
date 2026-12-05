"""Regressions for the diagnostic blocker and independently sized OT banks."""
from dataclasses import replace
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from distillation.config import Config,protocol
from distillation.teacher_bank import training_samples
from distillation.controlled_diagnostic import fixed_plan,source_inputs
import test_controlled_diagnostic as controlled_tests
import test_training_variant as variant_tests
from cluster import fork_training

class InvestigationRegressions(unittest.TestCase):
    def test_fork_policy_is_explicit_and_rejects_nonvariable_banks(self):
        fixture=variant_tests.TrainingVariantTests();fixture.setUp()
        try:
            with self.assertRaisesRegex(ValueError,'variable teacher bank'):
                fork_training.create_variant(fixture.source,fixture.output,ot_sample_policy='all_teachers')
            self.assertFalse(fixture.output.exists())
            fork_training.create_variant(fixture.source,fixture.output,ot_sample_policy='fixed',student_batch=8)
            actual=fork_training.validate_variant(fixture.output)['config']
            self.assertEqual(actual.student_batch,8)
            self.assertEqual(actual.ot_sample_policy,'fixed')
        finally:fixture.doCleanups()

    def test_all_teachers_keeps_ragged_targets_and_configurable_students(self):
        cfg=Config(variable_teacher_samples=True,teacher_samples=32,
                   ot_sample_policy='all_teachers',student_batch=8)
        rng=torch.Generator().manual_seed(9);before=rng.get_state().clone()
        for count in [17,24,32]:
            n,indices=training_samples(cfg,count,rng)
            self.assertEqual(n,8)
            self.assertEqual(indices.tolist(),list(range(count)))
        self.assertTrue(torch.equal(before,rng.get_state()))
        with self.assertRaises(ValueError):training_samples(cfg,33,rng)
        with self.assertRaises(ValueError):training_samples(replace(cfg,variable_teacher_samples=False),17,rng)

    def test_config_accepts_decoupled_policy_without_changing_geometry_identity(self):
        cfg=Config(teacher_source='cached_comparisons',variable_teacher_samples=True,
                   geometry_anchors='balanced_fill',teacher_samples=32,
                   ot_sample_policy='match_teacher',student_batch=32)
        changed=replace(cfg,ot_sample_policy='all_teachers',student_batch=8)
        self.assertEqual(protocol(cfg,['prompt']),protocol(changed,['prompt']))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'cfg.json';path.write_text(json.dumps(changed.to_dict()))
            self.assertEqual(Config.load(path),changed)

    def test_plan_has_no_padding_and_keeps_noise_when_teacher_count_changes(self):
        counts=[17,24,32,26]
        plan=fixed_plan(4,4,329,student_samples=8,teacher_samples=32,teacher_counts=counts)
        subset=fixed_plan(4,4,329,student_samples=8,teacher_samples=4,teacher_counts=counts)
        for p,s in zip(plan,subset):
            self.assertEqual(len(p['student_seeds']),8)
            self.assertEqual(p['student_seeds'],s['student_seeds'])
            self.assertEqual(p['teacher_indices'],list(range(counts[p['prompt_id']])))
            self.assertEqual(s['teacher_indices'],[0,1,2,3])
        for invalid in [[17,24],[17,24,32,1],[17,24,32,True]]:
            with self.assertRaises(ValueError):fixed_plan(4,4,329,teacher_counts=invalid)

    def test_source_accepts_valid_ragged_counts_and_rejects_underfilled_bank(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg,prompts,rows=controlled_tests.ControlledDiagnosticTests().make_source(root)
            cfg=replace(cfg,variable_teacher_samples=True,teacher_samples=32,
                        teacher_batch=32,min_teacher_samples=14,geometry_anchors='balanced_fill')
            for r,n in zip(rows[:4],[17,24,32,26]):r['images']=[f'{r["prompt_id"]}-{i}.png' for i in range(n)]
            (root/'comparison-features.pt').write_bytes(b'test receipt verification is mocked')
            def write():
                manifest=root/'data/comparisons.jsonl'
                manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                cfg.comparison_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()
                (root/'train-config.json').write_text(json.dumps(cfg.to_dict()))
                (root/'protocol.json').write_text(json.dumps(protocol(cfg,prompts)))
                (root/'geometry-integrity.json').write_text('{}')
            write()
            with patch('distillation.integrity.verify_geometry_receipt',return_value=True):
                actual,_,_=source_inputs(root);self.assertEqual(actual,cfg)
                rows[0]['images']=rows[0]['images'][:13];write()
                with self.assertRaises(ValueError):source_inputs(root)

if __name__=='__main__':unittest.main()
