#!/usr/bin/env python3
"""Export immutable prepared inputs as a verified, portable experiment bundle.

Only explicitly selected images, geometry caches and metadata are exported.
No model/adaptor/optimizer checkpoints are included. Uses Python stdlib only.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickletools
import re
import shutil
import stat
import tarfile
import zipfile

CHUNK = 1024 * 1024
CANONICAL = ('data/comparisons.jsonl', 'train-prompts.jsonl',
             'protocol.json', 'geometry-integrity.json', 'numerics-geometry.json')
ANCILLARY = ('resolved-config.json', 'request.json', 'data/selection.json',
             'geometry-report.json', 'prepared-models.json', 'status.json',
             'anchor-cache-transfer.json', 'subset-prompt-map.jsonl', 'environment.json',
             'materialization-report.json', 'subset-report.json')
DPO_METADATA = ('dpo-config.json', 'train-config.json', 'protocol.json',
                'initialization.json', 'trainable-parameters.json', 'numerics-training.json',
                'numerics-dpo-train.json', 'preference-provenance.json')
SECRETS = frozenset(('apikey','wandbapikey','hftoken','accesstoken','authtoken',
                     'password','authorization','secretkey','privatekey','credentials'))
IDENTITIES = frozenset(('username','account','hostname','nodename','nodelist',
                       'slurmjobid','slurmnodelist','slurmjobuser','slurmjobaccount','jobid'))
TOKEN = re.compile(r'\b(?:hf_[A-Za-z0-9]{20,}|(?:ghp|github_pat)_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b')
SHA = re.compile(r'[0-9a-f]{64}')


def utc(): return datetime.now(timezone.utc).isoformat()
def normalized(value): return re.sub('[^a-z0-9]', '', str(value).lower())
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def log(stage, **data): print('SHARE_BUNDLE ' + json.dumps(dict(stage=stage, **data)), flush=True)


def relative(value):
    if (not isinstance(value, str) or not value or '\\' in value or '\x00' in value
            or any(c in value for c in '\r\n') or value.startswith('/')
            or any(p in ('', '.', '..') for p in value.split('/'))):
        raise ValueError('Unsafe relative bundle path')
    return PurePosixPath(value)


def safe(root, name):
    path = Path(root)
    for parent in (path, *path.parents):
        if parent.is_symlink(): raise ValueError('Symlink ancestor is forbidden')
    for part in relative(str(name)).parts:
        path = path / part
        if path.is_symlink(): raise ValueError('Symlink input is forbidden: ' + str(name))
    return path


def file_hash(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    h = hashlib.sha256()
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode): raise ValueError('Expected regular file')
        for data in iter(lambda: stream.read(CHUNK), b''): h.update(data)
        after = os.fstat(stream.fileno())
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if identity(before) != identity(after): raise ValueError('Source changed while hashing')
    return h.hexdigest(), before.st_size, identity(before)


class Privacy:
    def __init__(self, roots=(), literals=()):
        self.roots = sorted([(str(Path(p).absolute()), replacement) for p, replacement in roots], key=lambda p:len(p[0]), reverse=True)
        self.literals = tuple(x for x in literals if len(x) >= 3)

    @lru_cache(maxsize=4096)
    def text(self, text):
        # Keep the detector's own source exportable without exempting it from
        # the same content checks applied to other documentation/helpers.
        private_key_header = '-----BEGIN ' + 'PRIVATE KEY-----'
        if TOKEN.search(text) or private_key_header in text:
            raise ValueError('Credential-like content is not exportable')
        for root, replacement in self.roots: text = text.replace(root, replacement)
        text = re.sub(r'/[^/\s\"\'<>`]+/share/data/[^/\s\"\'<>`]+', '/CLUSTER_STORAGE', text)
        text = re.sub(r'/(?:Users|home|sailhome|u)/[^/\s\"\'<>`]+', '/LOCAL_HOME', text)
        for value in self.literals:
            text = re.sub(r'(?<![A-Za-z0-9])'+re.escape(value)+r'(?![A-Za-z0-9])', 'PRIVATE_ID', text)
        return text

    def value(self, item):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                if normalized(key) in SECRETS and child not in (None, '', False):
                    raise ValueError('Credential field is not exportable')
                public = self.text(key)
                if public in result: raise ValueError('Metadata key collision after redaction')
                result[public] = 'PRIVATE_ID' if normalized(key) in IDENTITIES else self.value(child)
            return result
        if isinstance(item, list): return [self.value(x) for x in item]
        return self.text(item) if isinstance(item, str) else item

    def assert_canonical(self, value):
        if self.value(value) != value:
            raise ValueError('Canonical scientific metadata contains private identity; cannot change its hashes')

    def audit_tensor(self, path):
        # Inspect pickle strings without unpickling or allocating tensor storage.
        if not zipfile.is_zipfile(path): raise ValueError('Unsupported non-zip tensor serialization')
        with zipfile.ZipFile(path) as archive:
            entries = [x for x in archive.infolist() if x.filename.endswith('/data.pkl')]
            if len(entries) != 1 or entries[0].file_size > 32 * CHUNK:
                raise ValueError('Unexpected tensor pickle metadata')
            data = archive.read(entries[0])
        count = 0
        for opcode, value, position in pickletools.genops(data):
            if isinstance(value, str):
                if self.text(value) != value:
                    raise ValueError('Tensor metadata contains private identity')
                count += 1
        return count


def json_document(path):
    data = path.read_bytes()
    if path.suffix == '.jsonl':
        value = [json.loads(row) for row in data.splitlines() if row.strip()]
    else: value = json.loads(data)
    return data, value


def validate_rows(rows):
    if not rows: raise ValueError('Empty comparison manifest')
    images, splits, counts, image_splits = {}, Counter(), Counter(), {}
    train = []
    for index, row in enumerate(rows):
        if row.get('split') not in ('train', 'heldout'): raise ValueError('Unexpected prompt split')
        if row.get('prompt_id') != index: raise ValueError('Prompt IDs must match full manifest row ordering')
        splits[row['split']] += 1
        paths, hashes = row['images'], row['image_sha256']
        if len(paths) != len(hashes) or not paths or len(set(paths)) != len(paths):
            raise ValueError('Image paths/hashes are inconsistent')
        for path, checksum in zip(paths, hashes):
            p = relative(path)
            if p.parts[0] != 'images' or p.suffix.lower() not in ('.jpg','.jpeg','.png'):
                raise ValueError('Image path must be inside data/images')
            if not SHA.fullmatch(checksum): raise ValueError('Invalid expected image hash')
            if path in images and images[path] != checksum: raise ValueError('Conflicting image hash')
            if path in image_splits and image_splits[path] != row['split']:
                raise ValueError('An image appears in both training and held-out splits')
            image_splits[path] = row['split']
            images[path] = checksum
            counts[row['split']] += 1
        if row['split'] == 'train': train.append(row)
    if [row['prompt_id'] for row in train] != list(range(len(train))):
        raise ValueError('Training prompt IDs must match manifest ordering')
    return images, dict(splits), dict(counts), train


def validate_preferences(records, training):
    for row in records:
        pid = row.get('prompt_id')
        if type(pid) is not int or not 0 <= pid < len(training): raise ValueError('DPO prompt ID is outside training split')
        indices = row.get('image_indices')
        source = training[pid]
        if (not isinstance(indices, list) or len(indices) != 2 or indices[0] == indices[1]
                or any(type(i) is not int or not 0 <= i < len(source['images']) for i in indices)):
            raise ValueError('DPO image indices are invalid')
        if row.get('image_sha256') != [source['image_sha256'][i] for i in indices]:
            raise ValueError('DPO labels do not refer to these teacher images')
        if row.get('winner') not in (0, 1): raise ValueError('DPO winner must be binary')


def prepare(source, dpo_root, destination, *, literals=(), extra=(), link=True):
    source, dpo_root = (Path(os.path.abspath(p)) for p in (source, dpo_root))
    destination = Path(os.path.abspath(destination))
    if any(destination.is_relative_to(p) or p.is_relative_to(destination) for p in (source, dpo_root)):
        raise ValueError('Export and scientific source directories must be disjoint')
    safe(source.parent, source.name); safe(dpo_root.parent, dpo_root.name)
    safe(destination.parent, destination.name)
    if destination.exists(): raise ValueError('Export destination must be fresh')
    privacy = Privacy(((source, 'bundle:inputs'), (dpo_root, 'bundle:dpo')), literals)
    _, rows = json_document(safe(source, 'data/comparisons.jsonl'))
    privacy.assert_canonical(rows)
    images, splits, counts, training = validate_rows(rows)
    _, receipt = json_document(safe(source, 'geometry-integrity.json'))
    expected = receipt['sha256']
    required = {'geometry.pt','comparison-features.pt','data/comparisons.jsonl'}
    if not required.issubset(expected): raise ValueError('Incomplete geometry integrity receipt')
    if set(expected) != required: raise ValueError('Unexpected geometry receipt members')
    _, cfg = json_document(safe(source, 'resolved-config.json'))
    _, spec = json_document(safe(source, 'protocol.json'))
    _, train_prompts = json_document(safe(source, 'train-prompts.jsonl'))
    manifest_hash = file_hash(safe(source, 'data/comparisons.jsonl'))[0]
    if receipt.get('protocol_hash') != fingerprint(spec): raise ValueError('Geometry protocol hash changed')
    if any(obj.get(key) != manifest_hash for obj in (cfg,spec)
           for key in ('comparison_manifest_sha256','teacher_revision')):
        raise ValueError('Configuration/protocol comparison identity changed')
    if any(cfg[key] != value for key,value in spec.items() if key in cfg and key != 'prompts'):
        raise ValueError('Scientific configuration differs from the frozen protocol')
    wanted_prompts=[row['prompt'] for row in training]
    if [row['prompt'] for row in train_prompts] != wanted_prompts or spec.get('prompts') != wanted_prompts:
        raise ValueError('Training prompt ordering differs from the frozen geometry')
    heldout_file=safe(source,'heldout-prompts.jsonl')
    if heldout_file.exists():
        heldout_rows=json_document(heldout_file)[1]
        if [row['prompt'] for row in heldout_rows] != [row['prompt'] for row in rows if row['split']=='heldout']:
            raise ValueError('Held-out prompt ordering differs from the comparison manifest')
    _, preferences = json_document(safe(dpo_root, 'preferences.jsonl'))
    privacy.assert_canonical(preferences); validate_preferences(preferences, training)
    _, dpo_config = json_document(safe(dpo_root, 'dpo-config.json'))
    preferences_hash, _, _ = file_hash(safe(dpo_root, 'preferences.jsonl'))
    if any(dpo_config.get('source_files',{}).get(name) != expected[name] for name in required):
        raise ValueError('DPO frozen input hashes differ from the selected geometry')
    if dpo_config.get('preferences_sha256') != preferences_hash:
        raise ValueError('DPO preference hash differs from its configuration')
    destination.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=1, created_utc=utc(), status='preparing',
        purpose='Portable prepared inputs and labels; not a resumable training checkpoint',
        prompt_counts=splits, image_references=counts, unique_images=len(images),
        geometry_anchors_per_prompt=None, dpo_preferences=len(preferences), files=[],
        omissions=['Model weights and training checkpoints','Optimizer states','Full SD1.5 RGB anchor bank (not persisted)','Training generations (not persisted)','Credentials and private connection details'],
        verification='SHA256 and before/after stat checks of every included file. Images match manifest hashes; geometry matches its receipt. Tensor pickle strings checked without unpickling. Canonical scientific metadata remains byte-identical.')
    manifest_path = destination / 'manifest.json'
    write_json(manifest_path, manifest)

    def add(root, relative_name, target_name, *, canonical=False, binary=False, checksum=None):
        src = safe(root, relative_name); dst = safe(destination, target_name)
        if dst.exists(): raise ValueError('Duplicate export destination')
        original_hash, size, identity = file_hash(src)
        if checksum is not None and original_hash != checksum: raise ValueError('Source checksum mismatch: '+relative_name)
        tensor_strings = privacy.audit_tensor(src) if src.suffix == '.pt' else None
        dst.parent.mkdir(parents=True, exist_ok=True)
        if binary:
            if link:
                try: os.link(src, dst)
                except OSError: shutil.copyfile(src, dst)
            else: shutil.copyfile(src, dst)
            # Hash source was just checked; copy fallback is independently verified.
            current = os.stat(src)
            if identity != (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns):
                raise ValueError('Source changed during export')
            if os.stat(dst).st_ino != current.st_ino or os.stat(dst).st_dev != current.st_dev:
                exported_hash, exported_size, _ = file_hash(dst)
                if (exported_hash,exported_size) != (original_hash,size): raise ValueError('Copy verification failed')
            exported_hash, exported_size = original_hash, size
        else:
            raw, value = json_document(src)
            if hashlib.sha256(raw).hexdigest() != original_hash: raise ValueError('Metadata changed while reading')
            if canonical:
                privacy.assert_canonical(value); output = raw
            else:
                value = privacy.value(value)
                if target_name == 'inputs/resolved-config.json':
                    value['output'] = 'inputs'; value['prompts'] = 'inputs/train-prompts.jsonl'
                    manifest['geometry_anchors_per_prompt'] = value.get('geometry_anchor_total')
                output = (''.join(json.dumps(row,allow_nan=False)+'\n' for row in value) if src.suffix=='.jsonl'
                          else json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
            dst.write_bytes(output)
            exported_hash, exported_size = hashlib.sha256(output).hexdigest(), len(output)
        record = dict(path=target_name, bytes=exported_size, sha256=exported_hash,
                      original_sha256=original_hash, original_bytes=size,
                      canonical=canonical or binary, metadata_redacted=original_hash!=exported_hash)
        if tensor_strings is not None: record['tensor_pickle_strings_checked'] = tensor_strings
        manifest['files'].append(record)
        if len(manifest['files'])%1000==0: log('exporting',files=len(manifest['files']))

    for name in CANONICAL:
        add(source,name,'inputs/'+name,canonical=True,checksum=expected.get(name))
    if safe(source,'heldout-prompts.jsonl').exists():
        add(source,'heldout-prompts.jsonl','inputs/heldout-prompts.jsonl',canonical=True)
    for name in ANCILLARY:
        if safe(source,name).exists(): add(source,name,'inputs/'+name)
    for name in ('geometry.pt','comparison-features.pt'):
        add(source,name,'inputs/'+name,binary=True,checksum=expected[name])
    # The readiness marker is intentionally empty, not a checkpoint or status rewrite.
    marker = safe(source,'geometry.complete')
    if not marker.is_file() or marker.stat().st_size != 0: raise ValueError('Expected empty completed geometry marker')
    dst = safe(destination,'inputs/geometry.complete'); dst.write_bytes(b'')
    manifest['files'].append(dict(path='inputs/geometry.complete',bytes=0,sha256=hashlib.sha256(b'').hexdigest(),original_sha256=hashlib.sha256(b'').hexdigest(),original_bytes=0,canonical=True,metadata_redacted=False))
    for name, checksum in sorted(images.items()): add(source,'data/'+name,'inputs/data/'+name,binary=True,checksum=checksum)
    for index in range(len(rows)):
        name=f'geometry-anchors/original-compact/{index:06d}.pt'
        add(source,name,'inputs/'+name,binary=True)
    add(dpo_root,'preferences.jsonl','dpo/preferences.jsonl',canonical=True,checksum=preferences_hash)
    for name in DPO_METADATA:
        if safe(dpo_root,name).exists(): add(dpo_root,name,'dpo/'+name)
    for mapping in extra:
        name, sep, filename = mapping.partition('=')
        if not sep: raise ValueError('Extra file must be BUNDLE_NAME=SOURCE_PATH')
        path = relative(name)
        if len(path.parts)!=1 or path.suffix not in ('.md','.txt','.py','.json') or name in ('manifest.json',):
            raise ValueError('Extra files must be root-level documentation or verification helpers')
        src = Path(filename)
        safe(src.absolute().parent,src.name)
        before_hash,size,_=file_hash(src); raw=src.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=before_hash:raise ValueError('Extra file changed')
        if privacy.text(raw.decode())!=raw.decode():raise ValueError('Extra documentation contains private identity')
        dst=safe(destination,name)
        if dst.exists():raise ValueError('Duplicate extra file')
        dst.write_bytes(raw)
        manifest['files'].append(dict(path=name,bytes=size,sha256=before_hash,original_sha256=before_hash,original_bytes=size,canonical=True,metadata_redacted=False))
    manifest.update(status='complete', completed_utc=utc(),total_bytes=sum(x['bytes'] for x in manifest['files']))
    write_json(manifest_path,manifest)
    log('prepared',files=len(manifest['files']),bytes=manifest['total_bytes'])
    return manifest


class HashWriter:
    def __init__(self, stream):self.stream,self.hash,self.bytes=stream,hashlib.sha256(),0
    def write(self,data):
        count=self.stream.write(data)
        if count != len(data):raise OSError('Short archive write')
        self.hash.update(data);self.bytes+=count;return count
    def flush(self):self.stream.flush()


class HashReader:
    def __init__(self,stream):self.stream,self.hash=stream,hashlib.sha256()
    def read(self,size=-1):
        data=self.stream.read(size);self.hash.update(data);return data


def archive_bundle(bundle,archive):
    bundle=Path(os.path.abspath(bundle));archive=Path(os.path.abspath(archive))
    safe(bundle.parent,bundle.name);safe(archive.parent,archive.name)
    if archive.is_relative_to(bundle):raise ValueError('Archive must be outside the bundle')
    manifest_bytes=(bundle/'manifest.json').read_bytes();manifest=json.loads(manifest_bytes)
    if manifest['status']!='complete':raise ValueError('Only a completed bundle can be archived')
    entries=manifest['files']+[dict(path='manifest.json',bytes=len(manifest_bytes),sha256=hashlib.sha256(manifest_bytes).hexdigest())]
    if len({row['path'] for row in entries})!=len(entries):raise ValueError('Duplicate manifest paths')
    partial=archive.with_name(archive.name+'.partial')
    if archive.exists() or partial.exists():raise ValueError('Archive destination must be fresh')
    with partial.open('xb') as output:
        writer=HashWriter(output)
        with tarfile.open(fileobj=writer,mode='w|',format=tarfile.PAX_FORMAT) as tar:
            for index,row in enumerate(sorted(entries,key=lambda row:row['path'])):
                src=safe(bundle,row['path'])
                descriptor=os.open(src,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
                with os.fdopen(descriptor,'rb') as stream:
                    before=os.fstat(stream.fileno())
                    if not stat.S_ISREG(before.st_mode) or before.st_size!=row['bytes']:raise ValueError('Archive source size/type changed')
                    info=tarfile.TarInfo(bundle.name+'/'+str(relative(row['path'])))
                    info.size=before.st_size;info.mode=0o644;info.mtime=0;info.uid=info.gid=0;info.uname=info.gname=''
                    reader=HashReader(stream);tar.addfile(info,reader)
                    after=os.fstat(stream.fileno())
                    if reader.hash.hexdigest()!=row['sha256'] or (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                        raise ValueError('Archive source hash changed: '+row['path'])
                if (index+1)%1000==0:log('archiving',files=index+1,bytes=writer.bytes)
        writer.flush();os.fsync(output.fileno())
        result=dict(schema_version=1,archive=archive.name,sha256=writer.hash.hexdigest(),bytes=writer.bytes,files=len(entries),manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),completed_utc=utc())
    partial.rename(archive)
    write_json(archive.with_name(archive.name+'.receipt.json'),result)
    archive.with_name(archive.name+'.sha256').write_text(result['sha256']+'  '+archive.name+'\n')
    log('archive_complete',**result)
    return result


def verify_bundle(bundle):
    bundle=Path(os.path.abspath(bundle));safe(bundle.parent,bundle.name)
    manifest=json.loads((bundle/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Bundle is not complete')
    seen=set()
    for index,row in enumerate(manifest['files']):
        if row['path'] in seen:raise ValueError('Duplicate manifest path')
        seen.add(row['path']);sha,size,_=file_hash(safe(bundle,row['path']))
        if (sha,size)!=(row['sha256'],row['bytes']):raise ValueError('Bundle file does not match manifest: '+row['path'])
        if (index+1)%1000==0:log('verifying',files=index+1)
    log('verified',files=len(seen),bytes=sum(row['bytes'] for row in manifest['files']))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest='action',required=True)
    p=actions.add_parser('prepare');p.add_argument('--source',type=Path,required=True);p.add_argument('--dpo-root',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--redact-literal',action='append',default=[]);p.add_argument('--extra',action='append',default=[]);p.add_argument('--copy',action='store_true')
    p=actions.add_parser('archive');p.add_argument('--bundle',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    p=actions.add_parser('verify');p.add_argument('--bundle',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.source,args.dpo_root,args.destination,literals=args.redact_literal,extra=args.extra,link=not args.copy)
    elif args.action=='archive':archive_bundle(args.bundle,args.archive)
    else:verify_bundle(args.bundle)
if __name__=='__main__':main()
