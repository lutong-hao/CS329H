#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention
mkdir -p pretrained-geometry/models/pickscore pretrained-geometry/models/imagereward pretrained-geometry/vendor
export HF_HUB_DISABLE_TELEMETRY=1 PIP_NO_CACHE_DIR=1
env/bin/python -m pip install --no-deps 'timm==0.6.13' 'fairscale==0.4.13'
env/bin/python - <<'PY'
import json, urllib.request, pathlib, tarfile
from huggingface_hub import snapshot_download
p=pathlib.Path('pretrained-geometry')
r=json.load(open(p/'revisions.json'))
for repo,dest,patterns in [
 ('yuvalkirstain/PickScore_v1','pickscore',['*.json','merges.txt','vocab.json','model.safetensors']),
 ('zai-org/ImageReward','imagereward',['ImageReward.pt','med_config.json']),
 ('google-bert/bert-base-uncased','bert',['vocab.txt','tokenizer_config.json','config.json','tokenizer.json'])]:
 print('DOWNLOAD',repo,flush=True)
 snapshot_download(repo,revision=r['models'][repo],local_dir=p/'models'/dest,allow_patterns=patterns,max_workers=2)
url='https://api.github.com/repos/zai-org/ImageReward/tarball/'+r['imagereward_code_revision']
urllib.request.urlretrieve(url,p/'vendor/source.tgz')
with tarfile.open(p/'vendor/source.tgz') as t:
 for member in t.getmembers():
  target=(p/'vendor'/member.name).resolve()
  if not target.is_relative_to((p/'vendor').resolve()) or not (member.isfile() or member.isdir()):
   raise ValueError('Unsafe archive member')
 t.extractall(p/'vendor')
 src=p/'vendor'/t.getnames()[0].split('/')[0]
(p/'vendor/path.txt').write_text(str(src.resolve()))
print('SETUP_DONE',flush=True)
PY
