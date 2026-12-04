"""Root for locally collected experiment artifacts, separate from source code."""
import os
from pathlib import Path

RUN_ROOT = Path(os.environ.get('SPOT512_RUN_ROOT', 'output/spot512')).expanduser()
