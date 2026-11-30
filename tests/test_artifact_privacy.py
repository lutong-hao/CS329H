import json
from pathlib import Path
import unittest

from scripts.artifact_privacy import Redactor, numeric_records


class ArtifactPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.redactor = Redactor(Path('/example/project/repo'), Path('/example/project'))

    def test_scheduler_contexts_preserve_matching_experiment_numbers(self):
        text = ('Starting environment setup on worker-07.example.edu\n'
                'error: *** JOB 23456789 ON worker-2 CANCELLED AT 2026-01-02 DUE TO TIME LIMIT ***\n'
                'Submitted batch job 23456789\n'
                'SLURM_JOB_ID=23456789 NodeList=worker-[2,7]\n'
                'File /var/spool/slurmd/job23456789/slurm_script\n'
                'seed=23456789 step=1000 grad_norm=1.23456789 gpu_memory_gib=47.4\n')
        actual = self.redactor.text(text)
        self.assertNotIn('worker-', actual)
        self.assertNotIn('example.edu', actual)
        self.assertIn('JOB JOB_ID ON CLUSTER_HOST CANCELLED', actual)
        self.assertIn('SLURM_JOB_ID=JOB_ID NodeList=CLUSTER_HOST', actual)
        self.assertIn('/slurmd/job-JOB_ID/slurm_script', actual)
        self.assertIn('seed=23456789 step=1000 grad_norm=1.23456789 gpu_memory_gib=47.4', actual)

    def test_json_identity_fields_remain_valid_and_metrics_unchanged(self):
        record = {'job_id': 23456789, 'SLURM_ARRAY_TASK_ID': 3,
                  'hostname': 'worker-7', 'account': 'example-account',
                  'seed': 23456789, 'step': 1000, 'loss': 0.00017,
                  'gpu_memory_gib': 47.4, 'packages': {'torch': '2.8.0+cu126'}}
        before = json.dumps(record)
        after = self.redactor.document(Path('environment.json'), before)
        result = json.loads(after)
        self.assertEqual(result['job_id'], 'JOB_ID')
        self.assertEqual(result['SLURM_ARRAY_TASK_ID'], 'JOB_ID')
        self.assertEqual(result['hostname'], 'CLUSTER_HOST')
        self.assertEqual(result['account'], 'ACCOUNT')
        self.assertEqual(numeric_records(Path('environment.json'), before),
                         numeric_records(Path('environment.json'), after))
        self.assertEqual(result['packages'], record['packages'])

    def test_source_filename_reference_is_scrubbed_without_touching_checkpoints(self):
        value = '/storage/share/data/person/project/logs/experiment-variant-23456789.out'
        result = self.redactor.text(value)
        self.assertEqual(result, '/CLUSTER_STORAGE/project/logs/experiment-variant-JOB_ID.out')
        self.assertEqual(self.redactor.text('log-001.out checkpoint-001000/config.json'),
                         'log-001.out checkpoint-001000/config.json')
        self.assertEqual(self.redactor.text('person@login.example.edu'), 'ACCOUNT@CLUSTER_HOST')

    def test_jsonl_keeps_unmodified_lines_and_numeric_seeds(self):
        first = '{"step": 1, "seed": 23456789, "loss": 0.17}\n'
        second = '{"job_id":23456789,"source":"/example/project/repo/output/run"}\n'
        result = self.redactor.document(Path('stages.jsonl'), first + second)
        self.assertTrue(result.startswith(first))
        self.assertEqual(json.loads(result.splitlines()[1]),
                         {'job_id': 'JOB_ID', 'source': 'input:repo/output/run'})

    def test_idempotence_and_public_model_urls(self):
        text = ('/example/project/repo/output /example/project/runs /Users/example/cache '
                'node.example.edu job_id=23456789 https://huggingface.co/model/revision/0123456789')
        once = self.redactor.text(text)
        self.assertEqual(once, self.redactor.text(once))
        self.assertIn('input:repo/output input:project/runs /LOCAL_HOME/cache', once)
        self.assertIn('https://huggingface.co/model/revision/0123456789', once)

    def test_numeric_check_does_not_exempt_regular_ids(self):
        before = '{"prompt_id": 5, "seed": 23456789, "job_id": 23456789}'
        after = '{"prompt_id": 6, "seed": 23456789, "job_id": "JOB_ID"}'
        self.assertNotEqual(numeric_records(Path('evaluation.json'), before),
                            numeric_records(Path('evaluation.json'), after))

    def test_embedded_log_json_stays_valid(self):
        text = 'metadata={"job_id":23456789,"hostname":"worker-2","seed":23456789}'
        result = self.redactor.text(text)
        self.assertEqual(json.loads(result.split('=', 1)[1]),
                         {'job_id': 'JOB_ID', 'hostname': 'CLUSTER_HOST', 'seed': 23456789})


if __name__ == '__main__':
    unittest.main()
