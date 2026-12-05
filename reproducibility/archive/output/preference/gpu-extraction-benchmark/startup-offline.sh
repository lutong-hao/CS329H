#!/bin/bash
set -euo pipefail
mkdir -p /opt/siglip-gpu-benchmark
cd /opt/siglip-gpu-benchmark
exec > >(tee -a startup.log /dev/ttyS0) 2>&1
shutdown -h +115
nvidia-smi || true
echo GPU_BENCH_WAITING_FOR_PRIVATE_TRANSFER
