#!/usr/bin/env bash
set -euo pipefail
project=project-d7740101-852d-4c59-87c
name=cs329h-pickapic-l4
region=us-central1
describe='table(name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP:label=EXTERNAL_IP)'
existing=$(gcloud compute instances list --project="$project" --filter="name=$name" --format='value(zone.basename())')
if [[ -n "$existing" ]]; then
  gcloud compute instances list --project="$project" --filter="name=$name" --format="$describe"
  exit 0
fi
gcloud compute regions describe "$region" --project="$project" --format=json | python3 -c 'import json,sys; qs=[q for q in json.load(sys.stdin)["quotas"] if q["metric"]=="NVIDIA_L4_GPUS"]; print("Regional L4 quota:",qs or "not reported"); sys.exit("No available regional L4 quota") if qs and qs[0]["limit"]-qs[0]["usage"]<1 else None'
zones=$(gcloud compute machine-types list --project="$project" --filter="name=g2-standard-8" --format='value(zone.basename())' | awk '/^us-central1-[a-z]$/' | sort -u)
if [[ -z "$zones" ]]; then echo "No L4 zones available in $region"; exit 1; fi
image=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images --filter='name~^common-cu128-ubuntu-2204-nvidia-570- AND status=READY AND -deprecated.state:*' --sort-by='~creationTimestamp' --limit=1 --format='value(name)')
if [[ -z "$image" ]]; then echo 'No active CUDA 12.8 Deep Learning VM image found'; exit 1; fi
work=$(mktemp -d)
trap 'rm -f "$work/startup.sh" "$work/sshkey" "$work/errors"; rmdir "$work"' EXIT
cat > "$work/startup.sh" <<'END_SIGLIP_STARTUP'
#!/bin/bash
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
STAGE=siglip
EXPECTED=35b65fa4f96fd7353d9b0d75c76eb02ffbc7a0c433d14b6c514421ea1170495a
BUCKET=''
if test -f "$STAGE.success"; then exit 0; fi
base64 -d > code.tar.gz <<'END_PAYLOAD'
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
END_PAYLOAD
echo '7a953211b6f85d905ec0e5993d67a3aa59ea20c72513b257403e40614b915d14  code.tar.gz' | sha256sum --check
tar xzf code.tar.gz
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
END_SIGLIP_STARTUP
echo "43a7eb404660d1468349e81a10c6d266d3ea956b0471bee3bdfdfa0b9b9ef60c  $work/startup.sh" | sha256sum -c -
printf '%s\n' 'gabrielvisotsky:ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQC7rMwmyYrhYPI8+oUa5WsZYYtst0fPwNjRMKfPIpXsmUlit6wl6ijNO8OJlPyz9tNxStXyGx8Q+QG9B0Sqkln+uKArfpnWDDJ0nd7XjIpUBWjk52LxIXLD4hP9GpG5NxCejgh32ctW2EM9WDTpRGJ33NvGJIJEmXrvonPnhtSsoDw1jBW1KqxFjRJCkiEKxHOIeoY5Sfu23OGvN5uHpMBXeTKuW24IeFfpnSCBTaLM1uPlriLJHveqY88aIPxPXPKKAHXku8qk06K/odq6vmCOg8QpV6xS+mnva17UDyVVpEuUk2CM+KnqemFAq5DPydkti1Q6jQtP8sKEslOFdKiqk7MlyfYpJm/wwPL7Q+OiN/7mLVU5s1chp2bW+o4U+W3xZtlgC4z9yet13bNOLyeyNYd3qtgCY3Hw2RmiEtvZBO/MQ66Cc6QP+EtNmkrZVKepLoxvv9RzkgcGV0TT1g4uCxigXCx/WcX/EiWCaqhsVOJmq6yPKcWTy1jnqjlXJdk=' > "$work/sshkey"
for zone in $zones; do
  if gcloud compute instances create "$name" --project="$project" --zone="$zone" \
      --machine-type=g2-standard-8 --accelerator=type=nvidia-l4,count=1 \
      --image-project=deeplearning-platform-release --image="$image" \
      --boot-disk-size=100GB --boot-disk-type=pd-balanced --no-boot-disk-auto-delete \
      --maintenance-policy=TERMINATE --no-restart-on-failure --max-run-duration=6h \
      --instance-termination-action=STOP --no-service-account --no-scopes \
      --metadata-from-file="startup-script=$work/startup.sh,ssh-keys=$work/sshkey" 2>"$work/errors"; then
    gcloud compute instances describe "$name" --project="$project" --zone="$zone" --format="$describe"
    exit 0
  fi
  cat "$work/errors" >&2
  if ! grep -Eqi 'ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources' "$work/errors"; then exit 1; fi
done
echo 'All eligible Iowa zones reported insufficient capacity.' >&2
exit 1
