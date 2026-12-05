#!/bin/bash
set -euo pipefail
exec > /var/log/subspace-setup.log 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv
python3 -m venv /opt/subspace-env
/opt/subspace-env/bin/pip -q install numpy==1.26.4 scipy==1.15.3
touch /opt/subspace-ready
