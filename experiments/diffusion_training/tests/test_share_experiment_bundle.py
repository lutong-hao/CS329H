import hashlib
import json
import pickle
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from scripts import share_experiment_bundle as share


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value)+'\n')
def tensor(path, value=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('tensor/data.pkl',pickle.dumps({'geometry':'valid'} if value is None else value))
        z.writestr('tensor/data/0',b'fake tensor bytes')


class SharingBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name).resolve();self.source=self.base/'source';self.dpo=self.base/'dpo';self.out=self.base/'bundle'
        self.source.mkdir();self.dpo.mkdir()
        (self.source/'data/images').mkdir(parents=True)
        for name,raw in [('a.jpg',b'image A'),('b.jpg',b'image B'),('c.jpg',b'image C'),('d.jpg',b'image D')]:
            (self.source/'data/images'/name).write_bytes(raw)
        self.rows=[]
        for i,(split,names) in enumerate([('train',['a.jpg','b.jpg']),('heldout',['c.jpg','d.jpg'])]):
            self.rows.append(dict(prompt_id=i,prompt='prompt '+str(i),split=split,
                images=['images/'+n for n in names],image_sha256=[sha(self.source/'data/images'/n) for n in names]))
        (self.source/'data/comparisons.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        (self.source/'train-prompts.jsonl').write_text(json.dumps({'prompt':'prompt 0'})+'\n')
        (self.source/'heldout-prompts.jsonl').write_text(json.dumps({'prompt':'prompt 1'})+'\n')
        manifest_hash=sha(self.source/'data/comparisons.jsonl')
        save(self.source/'protocol.json',{'version':5,'prompts':['prompt 0'],'comparison_manifest_sha256':manifest_hash,'teacher_revision':manifest_hash})
        save(self.source/'numerics-geometry.json',{'status':'complete','precision':'fp32'})
        save(self.source/'resolved-config.json',{'output':str(self.source),'prompts':str(self.source/'train-prompts.jsonl'),'geometry_anchor_total':64,'rank':64,'comparison_manifest_sha256':manifest_hash,'teacher_revision':manifest_hash})
        save(self.source/'status.json',{'status':'ready_for_training'})
        save(self.source/'request.json',{'source':str(self.source),'account':'private-user'})
        tensor(self.source/'geometry.pt');tensor(self.source/'comparison-features.pt')
        for i in range(2):tensor(self.source/f'geometry-anchors/original-compact/{i:06d}.pt',{'prompt':i,'seeds':[1,2]})
        receipt={'schema_version':1,'protocol_hash':share.fingerprint(json.loads((self.source/'protocol.json').read_text())),'sha256':{name:sha(self.source/name) for name in ('geometry.pt','comparison-features.pt','data/comparisons.jsonl')}}
        save(self.source/'geometry-integrity.json',receipt)
        (self.source/'geometry.complete').touch()
        self.preferences=[dict(prompt_id=0,image_indices=[0,1],image_sha256=self.rows[0]['image_sha256'],winner=0)]
        self.write_preferences()

    def write_preferences(self):
        (self.dpo/'preferences.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.preferences))
        save(self.dpo/'dpo-config.json',{'source_run':str(self.source),'preferences_sha256':sha(self.dpo/'preferences.jsonl'),'source_files':json.loads((self.source/'geometry-integrity.json').read_text())['sha256']})

    def prepare(self, **kw):return share.prepare(self.source,self.dpo,self.out,literals=['private-user'],**kw)

    def test_export_preserves_canonical_bytes_and_source_and_is_self_verifying(self):
        before={str(p.relative_to(self.source)):sha(p) for p in self.source.rglob('*') if p.is_file()}
        report=self.prepare()
        self.assertEqual(report['unique_images'],4)
        self.assertEqual(report['prompt_counts'],{'train':1,'heldout':1})
        self.assertEqual(report['geometry_anchors_per_prompt'],64)
        self.assertEqual((self.out/'inputs/data/comparisons.jsonl').read_bytes(),(self.source/'data/comparisons.jsonl').read_bytes())
        self.assertEqual((self.out/'dpo/preferences.jsonl').read_bytes(),(self.dpo/'preferences.jsonl').read_bytes())
        cfg=json.loads((self.out/'inputs/resolved-config.json').read_text())
        self.assertEqual(cfg['output'],'inputs');self.assertEqual(cfg['rank'],64)
        self.assertNotIn(str(self.source),(self.out/'inputs/request.json').read_text())
        self.assertEqual(before,{str(p.relative_to(self.source)):sha(p) for p in self.source.rglob('*') if p.is_file()})
        self.assertEqual(share.verify_bundle(self.out)['files'],report['files'])

    def test_archive_has_regular_files_no_private_owners_and_verified_hash(self):
        self.prepare();archive=self.base/'bundle.tar'
        receipt=share.archive_bundle(self.out,archive)
        self.assertEqual(receipt['sha256'],sha(archive))
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                self.assertTrue(member.isfile());self.assertEqual(member.uid,0);self.assertEqual(member.gid,0)
                self.assertEqual(member.uname,'');self.assertEqual(member.gname,'');self.assertEqual(member.mtime,0)
                self.assertTrue(member.name.startswith('bundle/'))
            self.assertEqual(tar.extractfile('bundle/inputs/data/images/a.jpg').read(),b'image A')

    def test_bad_image_hash_rejected(self):
        (self.source/'data/images/a.jpg').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):self.prepare()

    def test_dpo_hash_or_image_mapping_rejected(self):
        self.preferences[0]['image_sha256']=['0'*64]*2;self.write_preferences()
        with self.assertRaisesRegex(ValueError,'do not refer'):self.prepare()
        self.assertFalse(self.out.exists())

    def test_symlink_and_escape_fail_before_export(self):
        image=self.source/'data/images/a.jpg';image.unlink();image.symlink_to(self.source/'geometry.pt')
        with self.assertRaisesRegex(ValueError,'Symlink'):self.prepare()
        for name in ('../escape','/absolute','a//b','a\\b'):
            with self.assertRaises(ValueError):share.relative(name)

    def test_tensor_private_metadata_rejected_without_unpickling(self):
        tensor(self.source/'geometry.pt',{'private':str(self.source/'secret')})
        receipt=json.loads((self.source/'geometry-integrity.json').read_text())
        receipt['sha256']['geometry.pt']=sha(self.source/'geometry.pt');save(self.source/'geometry-integrity.json',receipt)
        self.write_preferences()
        with self.assertRaisesRegex(ValueError,'Tensor metadata'):self.prepare()

    def test_archive_detects_post_export_source_change(self):
        self.prepare();(self.source/'data/images/a.jpg').write_bytes(b'changed')
        with self.assertRaises(ValueError):share.archive_bundle(self.out,self.base/'bundle.tar')
        self.assertFalse((self.base/'bundle.tar').exists())
        self.assertTrue((self.base/'bundle.tar.partial').exists())

    def test_canonical_private_values_fail_and_sanitized_key_collisions_fail(self):
        save(self.source/'protocol.json',{'output':str(self.source)})
        with self.assertRaises(ValueError):self.prepare()
        privacy=share.Privacy(literals=['private-user'])
        with self.assertRaisesRegex(ValueError,'collision'):
            privacy.value({'private-user':1,'PRIVATE_ID':2})

    def test_no_unrequested_files_and_extra_verifier_is_hashed(self):
        (self.source/'.netrc').write_text('do not read')
        (self.source/'model.safetensors').write_bytes(b'do not include')
        readme=self.base/'README.md';readme.write_text('Portable data, no checkpoints.\n')
        report=self.prepare(extra=['README.md='+str(readme)],link=False)
        paths={r['path'] for r in report['files']}
        self.assertIn('README.md',paths)
        self.assertFalse(any('.netrc' in p or 'safetensors' in p for p in paths))
        with self.assertRaisesRegex(ValueError,'fresh'):self.prepare()

    def test_real_exporter_can_be_bundled_without_bypassing_privacy(self):
        exporter=Path(share.__file__).resolve()
        report=self.prepare(extra=['verify_bundle.py='+str(exporter)])
        delivered=self.out/'verify_bundle.py'
        self.assertEqual(delivered.read_bytes(),exporter.read_bytes())
        row=next(row for row in report['files'] if row['path']=='verify_bundle.py')
        self.assertEqual(row['sha256'],sha(exporter))
        self.assertEqual(share.verify_bundle(self.out)['files'],report['files'])

    def test_private_key_header_and_api_tokens_are_still_rejected(self):
        privacy=share.Privacy()
        for value in ('-----BEGIN PRIVATE KEY-----\nexample\n-----END PRIVATE KEY-----',
                      'hf_'+'a'*32, 'github_pat_'+'b'*32, 'sk-'+'c'*32):
            with self.subTest(value=value[:20]):
                with self.assertRaisesRegex(ValueError,'Credential-like'):
                    privacy.text(value)

    def test_optional_heldout_file_and_cross_split_leakage(self):
        (self.source/'heldout-prompts.jsonl').unlink()
        self.prepare()
        self.assertFalse((self.out/'inputs/heldout-prompts.jsonl').exists())
        rows=json.loads(json.dumps(self.rows))
        rows[1]['images'][0]=rows[0]['images'][0]
        rows[1]['image_sha256'][0]=rows[0]['image_sha256'][0]
        with self.assertRaisesRegex(ValueError,'both training'):
            share.validate_rows(rows)

    def test_protocol_and_prompt_identity_checks_fail_before_export(self):
        cfg=json.loads((self.source/'resolved-config.json').read_text())
        cfg['comparison_manifest_sha256']='0'*64
        save(self.source/'resolved-config.json',cfg)
        with self.assertRaisesRegex(ValueError,'identity changed'):self.prepare()
        self.assertFalse(self.out.exists())

    def test_verify_rejects_modified_file_and_unsafe_manifest(self):
        self.prepare();(self.out/'inputs/resolved-config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'does not match'):share.verify_bundle(self.out)
        m=json.loads((self.out/'manifest.json').read_text());m['files'][0]['path']='../escape';save(self.out/'manifest.json',m)
        with self.assertRaises(ValueError):share.verify_bundle(self.out)


if __name__=='__main__':unittest.main()
