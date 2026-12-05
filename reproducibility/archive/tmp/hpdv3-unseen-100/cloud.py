import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

root = Path.cwd()
stage = root / 'tmp/hpdv3-unseen-100'
shared = root / 'tmp/rae-cloud-test'
holdout = root / 'output/preference/hpdv3-unseen-100'
remote = '/home/gabrielvisotsky/hpdv3-unseen-100-20261205'
vm = 'cs329h-siglip-attention-d'
target = 'gabrielvisotsky@' + vm
flags = ['--project=project-d7740101-852d-4c59-87c', '--zone=us-east1-d', '--quiet']
env = dict(os.environ, CLOUDSDK_PYTHON='/Users/gabrielvisotsky/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3')


def compute(command, *args, **kwargs):
    return subprocess.run([str(shared / 'google-cloud-sdk/bin/gcloud'), 'compute', *command, *args, *flags], env=env, **kwargs)


def ssh(command, **kwargs):
    return compute(['ssh'], target, '--ssh-flag=-o ConnectTimeout=8', '--command', command, **kwargs)


def upload(files, destination):
    compute(['scp'], *map(str, files), target + ':' + destination, check=True)


if sys.argv[1] == 'launch':
    for attempt in range(8):
        check = ssh(f'test -d /opt/siglip-attention/hpdv3-geometry/images && test -r /opt/siglip-attention/pretrained-geometry/models/pickscore/model.safetensors && mkdir -p {remote}/holdout', capture_output=True, text=True)
        if check.returncode == 0:
            break
        if attempt == 7:
            raise RuntimeError(check.stderr)
        time.sleep(5)
    upload([holdout / 'manifest.jsonl', holdout / 'selection.json'], remote + '/holdout/')
    upload([shared / name for name in ('score_shared_cloud.py', 'checkpoint-spec.json', 'lora-spec.json')]
           + [root / 'output/preference/pickapic-v2-validation/score_validation_unique.py',
              root / 'preference/attention_large.py', root / 'preference/siglip_lora.py', stage / 'score_pickscore.py'], remote + '/')
    rows = [json.loads(line) for line in (holdout / 'manifest.jsonl').read_text().splitlines()]
    files = {row[f'path_{side}']: row[f'image_{side}_sha256'] for row in rows for side in 'ab'}
    assert len(files) == 100
    (stage / 'image-checksums.txt').write_text(''.join(f'{digest}  {path}\n' for path, digest in files.items()))
    upload([stage / 'image-checksums.txt'], remote + '/')
    check_images = f'cd {remote} && ln -sfn /opt/siglip-attention/hpdv3-geometry/images images && sha256sum --quiet -c image-checksums.txt && cut -c 67- image-checksums.txt | tar -cf pair-images.tar -T -'
    ssh(check_images, check=True)
    pipeline = f'''cd {remote} || exit 1
export PYTHONPATH=/opt/siglip-attention
p=/opt/siglip-attention/env/bin/python
for group in frozen lora pickscore; do
  case "$group" in
    frozen) "$p" -u score_shared_cloud.py --spec checkpoint-spec.json --out frozen >frozen.log 2>&1 ;;
    lora) "$p" -u score_shared_cloud.py --spec lora-spec.json --out lora >lora.log 2>&1 ;;
    pickscore) "$p" -u score_pickscore.py >pickscore.log 2>&1 ;;
  esac
  printf '%s\\n' "$?" >"$group.exit"
done
'''
    ssh('nohup bash -c ' + shlex.quote(pipeline) + ' </dev/null >/dev/null 2>&1 &', check=True)
    print('VM scoring started. All 100 image hashes verified.', flush=True)
    compute(['scp'], target + ':' + remote + '/pair-images.tar', str(stage / 'pair-images.tar'), check=True)
    subprocess.run(['tar', '-xf', str(stage / 'pair-images.tar'), '-C', str(stage)], check=True)
    for path, digest in files.items():
        assert hashlib.sha256((stage / path).read_bytes()).hexdigest() == digest
    print('All 100 images are available and verified locally.', flush=True)
elif sys.argv[1] == 'status':
    ssh(f'cd {remote} && for group in frozen lora pickscore; do if test -f "$group.exit"; then printf "%s exit " "$group"; cat "$group.exit"; fi; if test -f "$group.log"; then tail -n 3 "$group.log"; fi; done', check=True)
elif sys.argv[1] == 'collect':
    groups = sys.argv[2:] or ('frozen', 'lora', 'pickscore')
    for group in groups:
        assert group in ('frozen', 'lora', 'pickscore')
        for filename in ('report.json', 'predictions.jsonl'):
            compute(['scp'], target + ':' + remote + f'/{group}/{filename}', str(holdout / f'{group}-{filename}'), check=True)
elif sys.argv[1] == 'audit':
    upload([shared / 'prepare_holdout.py', stage / 'audit_cloud.py'], remote + '/')
    ssh(f'cd {remote} && /opt/siglip-attention/env/bin/python audit_cloud.py', check=True)
    compute(['scp'], target + ':' + remote + '/cloud-overlap.json', str(holdout / 'cloud-overlap.json'), check=True)
elif sys.argv[1] == 'await-pickscore':
    wait = f'cd {remote} && for _ in $(seq 1 10); do if test -f pickscore.exit; then tail -n 8 pickscore.log; test "$(cat pickscore.exit)" = 0; exit $?; fi; sleep 5; done; tail -n 8 pickscore.log; exit 2'
    ssh(wait, check=True)
    for filename in ('report.json', 'predictions.jsonl'):
        compute(['scp'], target + ':' + remote + f'/pickscore/{filename}', str(holdout / f'pickscore-{filename}'), check=True)
