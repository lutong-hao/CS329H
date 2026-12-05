"""Build a self-contained startup script for the regular Compute Engine form."""
import argparse
import base64
import hashlib
import io
import shlex
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(stage, manifest_sha, destination, bucket):
    files = ["requirements.txt", "prepare.py", "siglip.py", "qwen.py", "common.py", "evaluate.py"]
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for filename in files:
            tar.add(HERE / filename, arcname=filename, recursive=False)
    payload = archive.getvalue()
    script = """#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/pickapic
cd /opt/pickapic
exec > >(tee -a job.log /dev/ttyS0) 2>&1
exec 9>job.lock
flock -n 9 || exit 0
finish() {
    code=$?
    trap - EXIT
    echo "$code" > exit-code
    echo "Pick-a-Pic job finished with exit code $code"
    sync
    systemctl --no-block poweroff
}
trap finish EXIT
"""
    script += f"STAGE={shlex.quote(stage)}\nEXPECTED={shlex.quote(manifest_sha)}\nBUCKET={shlex.quote(bucket)}\n"
    script += "if test -f \"$STAGE.success\"; then exit 0; fi\n"
    script += "base64 -d > code.tar.gz <<'END_PAYLOAD'\n" + base64.b64encode(payload).decode() + "\nEND_PAYLOAD\n"
    script += f"echo '{hashlib.sha256(payload).hexdigest()}  code.tar.gz' | sha256sum --check\n"
    script += """tar xzf code.tar.gz
export PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_XET=1
nvidia-smi
python3 -m venv env
env/bin/pip install --upgrade 'pip==25.2'
env/bin/pip install 'pyarrow==18.1.0' 'Pillow==11.3.0'
env/bin/pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128'
env/bin/pip install -r requirements.txt
env/bin/pip freeze > environment.txt
mkdir -p data results
export PATH="$PWD/env/bin:$PATH"
if [[ "$STAGE" == qwen && -n "$BUCKET" ]]; then
    gcloud storage cp "$BUCKET/$EXPECTED/dataset.tar" dataset.tar
    tar xf dataset.tar
else
    python prepare.py data
fi
if [[ "$EXPECTED" == auto && "$STAGE" == siglip ]]; then
    EXPECTED=$(sha256sum data/manifest.jsonl | cut -d " " -f 1)
else
    echo "$EXPECTED  data/manifest.jsonl" | sha256sum --check
fi
echo "Dataset manifest SHA256 $EXPECTED"
if [[ "$STAGE" == siglip ]]; then
    if [[ -n "$BUCKET" ]]; then
        tar cf dataset.tar data/images data/manifest.jsonl
        gcloud storage cp dataset.tar "$BUCKET/$EXPECTED/dataset.tar"
    fi
    python siglip.py data results/siglip
    python evaluate.py data results/siglip-metrics.json --siglip results/siglip
else
    python qwen.py smoke data results/qwen
    cat results/qwen/smoke/benchmark.json
    python qwen.py full data results/qwen
fi
if [[ -n "$BUCKET" ]]; then
    gcloud storage rsync --recursive results "$BUCKET/$EXPECTED/results/"
fi
touch "$STAGE.success"
"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(script)
    if destination.stat().st_size >= 256*1024:
        raise ValueError("Startup script exceeds the metadata limit")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["siglip", "qwen"])
    p.add_argument("manifest_sha")
    p.add_argument("destination", type=Path)
    p.add_argument("--bucket", default="", help="Existing private gs:// bucket writable by the VM")
    args = p.parse_args()
    build(args.stage,args.manifest_sha,args.destination,args.bucket)
