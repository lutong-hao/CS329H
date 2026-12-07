#!/usr/bin/env bash
# Explicit fresh 512px campaign. Existing 256px launchers are not sourced.
set -euo pipefail
pick_512_repo="${PICK_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$pick_512_repo"
exec "${PICK_COORDINATOR_PYTHON:-python3}" cluster/public1k512.py "$@"
