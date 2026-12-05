import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from scripts import summarize_public_training as overview


class PublicOverviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / 'bundle'
        self.root.mkdir()
        self.files = []

    def add(self, name, value, *, jsonl=False, compressed=False, plain=False):
        raw = (value if plain else ''.join(json.dumps(row)+'\n' for row in value) if jsonl
               else json.dumps(value)).encode()
        payload = gzip.compress(raw, mtime=0) if compressed else raw
        name += '.gz' if compressed else ''
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        self.files.append(dict(path=name, public_sha256=overview.sha(payload), public_bytes=len(payload),
                               redacted_uncompressed_sha256=overview.sha(raw)))

    def seal(self):
        (self.root / 'manifest.json').write_text(json.dumps(dict(files=self.files,
            captured_utc='2026-12-03T00:00:00Z', collection_status='partial')))

    def run_fixture(self, name, *, updates=4, count=4, dpo=False, weight=.01, compressed=False):
        rows = [dict(step=i+1, loss=3-i*.2, transport=.2, preservation=280-i*20,
                     grad_norm=[.5, 2., 8., 1.][i]) for i in range(count)]
        self.add(name + '/train.jsonl', rows, jsonl=True, compressed=compressed)
        self.add(name + '/train-config.json', dict(updates=updates, preservation_weight=weight,
                                                  max_grad_norm=1., learning_rate=1e-5))
        self.add(name + '/status.json', dict(status='complete' if count==updates else 'running'))
        if dpo:
            self.add(name + '/dpo-config.json', dict(beta=5000))

    def eval_fixture(self, root, run, step, *, status='complete', gain=.03):
        path = root + f'/checkpoint-{step:06d}'
        self.add(path + '/evaluation-report.json', dict(checkpoint=f'/CLUSTER_STORAGE/project/output/{run}/checkpoint-{step:06d}',
            heldout_prompts=200, samples_per_prompt=4, metrics={
                'pickscore_gain': dict(mean=gain, ci95=[-.02,.08]),
                'pickscore_win_fraction': dict(mean=.52, ci95=[.4,.6]),
                'preservation_squared': dict(mean=5.0, ci95=[4.,6.])}))
        self.add(path + '/status.json', dict(status=status))

    def test_partial_training_and_pending_dpo_final_are_not_promoted(self):
        self.run_fixture('public1k64-pres1e-2', compressed=True)
        self.run_fixture('public1k64-pres5e-3', count=2, weight=.005)
        self.run_fixture('public1k64-dpo-run', dpo=True)
        self.eval_fixture('arbitrary-output', 'public1k64-pres1e-2', 4)
        self.eval_fixture('benchmark-dpo-output', 'public1k64-dpo-run', 1)
        self.seal()
        summary = overview.generate(self.root, self.root/'overview', make_plots=False)
        by_name = {run['run']: run for run in summary['runs']}
        self.assertEqual(by_name['public1k64-pres5e-3']['training_progress'], 'partial training trace')
        self.assertEqual(by_name['public1k64-pres5e-3']['recorded_updates'], 2)
        dpo = by_name['public1k64-dpo-run']
        self.assertIsNone(dpo['final_evaluation'])
        self.assertIn('pending', dpo['final_evaluation_status'])
        self.assertEqual(dpo['latest_completed_evaluation']['checkpoint_step'], 1)
        self.assertIsNone(dpo['preservation_weight'])
        ot = by_name['public1k64-pres1e-2']
        self.assertEqual(ot['clipping']['exceed_fraction'], .5)
        self.assertEqual(ot['clipping']['median_pre_clipping_norm'], 1.5)
        self.assertEqual(ot['final_evaluation']['heldout_prompts'], 200)
        with (self.root/'overview/summary.csv').open() as stream:
            table = {row['run']: row for row in csv.DictReader(stream)}
        self.assertEqual(table['public1k64-dpo-run']['final_pickscore_gain'], '')
        self.assertEqual(table['public1k64-pres1e-2']['final_pickscore_gain'], '0.03')
        manifest = json.loads((self.root/'overview/derived-manifest.json').read_text())
        self.assertIn('public1k64-pres1e-2/train.jsonl.gz', manifest['inputs'])
        self.assertTrue(any('not comparable' in note for note in summary['limitations']))

    def test_final_report_with_incomplete_status_is_not_final(self):
        self.run_fixture('run')
        self.eval_fixture('evaluation', 'run', 4, status='running')
        self.seal()
        summary, _ = overview.summarize(overview.Bundle(self.root))
        self.assertIsNone(summary['runs'][0]['final_evaluation'])

    def test_missing_clip_threshold_stays_unknown(self):
        self.add('run/train.jsonl', [dict(step=1,loss=.3,grad_norm=4.)], jsonl=True)
        self.add('run/train-config.json', dict(updates=100))
        self.seal()
        summary, _ = overview.summarize(overview.Bundle(self.root))
        self.assertIsNone(summary['runs'][0]['clipping']['exceed_fraction'])
        self.assertEqual(summary['runs'][0]['clipping']['median_pre_clipping_norm'], 4.)

    def test_unstructured_training_log_fallback_keeps_successful_rows_only(self):
        self.add('run/train.log', 'loading models\n{"step":1,"loss":0.5,"grad_norm":2}\n'
            'AMP_RETRY {"step":2,"attempt":1,"loss":0.9}\n{"step":2,"loss":0.4,"grad_norm":3}\n', plain=True)
        self.seal()
        summary, _ = overview.summarize(overview.Bundle(self.root))
        self.assertEqual(summary['runs'][0]['recorded_updates'], 2)
        self.assertEqual(summary['runs'][0]['trace_source'], 'stdout log fallback')

    def test_corrupt_artifact_or_duplicate_training_steps_fail_closed(self):
        self.run_fixture('run')
        self.seal()
        (self.root/'run/train.jsonl').write_text('{"step":1,"loss":1}\n')
        with self.assertRaisesRegex(ValueError, 'hash/size'):
            overview.summarize(overview.Bundle(self.root))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            overview.training_rows('{"step":1,"loss":1}\n{"step":1,"loss":1}\n')

    def test_static_plot_outputs_and_derived_hashes(self):
        self.run_fixture('run')
        self.seal()
        overview.generate(self.root, self.root/'overview')
        manifest = json.loads((self.root/'overview/derived-manifest.json').read_text())
        for filename in ('training-curves.png', 'training-curves.pdf'):
            data = (self.root/'overview'/filename).read_bytes()
            self.assertGreater(len(data), 1000)
            self.assertEqual(overview.sha(data), manifest['files'][filename]['sha256'])
        with self.assertRaises(FileExistsError):
            overview.generate(self.root, self.root/'overview')


if __name__ == '__main__':
    unittest.main()
