"""Opt-in numerical policy shared by diagnostics and explicitly configured runs."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


_WORKSPACE = 'CUBLAS_WORKSPACE_CONFIG'
_VALID_WORKSPACES = {':4096:8', ':16:8'}
POLICY_VERSION = 1


def source_strict_numerics(source):
    """Read a saved run policy before a diagnostic can initialize CUDA."""
    if source is None:
        return False
    from .config import Config
    root = Path(source)
    for name in ('train-config.json', 'resolved-config.json'):
        path = root / name
        if path.is_file():
            return Config.load(path).strict_numerics
    return False  # The runner reports the ordinary missing-source error.


def numerics_settings():
    """Read backend flags without initializing CUDA or constructing a model."""
    return {
        'cuda_initialized': torch.cuda.is_initialized(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'sdpa_backends': {
            'math': torch.backends.cuda.math_sdp_enabled(),
            'flash': torch.backends.cuda.flash_sdp_enabled(),
            'efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'cudnn': torch.backends.cuda.cudnn_sdp_enabled(),
        },
        'cublas_workspace_config': os.environ.get(_WORKSPACE),
    }


def _restore_flags(settings):
    # Set the precision string LAST: writing allow_tf32=True changes "medium"
    # to "high" in PyTorch 2.8, even when the Boolean was already true.
    torch.backends.cuda.matmul.allow_tf32 = settings['cuda_matmul_allow_tf32']
    torch.set_float32_matmul_precision(settings['float32_matmul_precision'])
    torch.backends.cudnn.allow_tf32 = settings['cudnn_allow_tf32']
    torch.backends.cudnn.benchmark = settings['cudnn_benchmark']
    torch.backends.cudnn.deterministic = settings['cudnn_deterministic']
    torch.use_deterministic_algorithms(
        settings['deterministic_algorithms'], warn_only=settings['deterministic_warn_only'])


@contextmanager
def strict_numerics(enabled=True):
    """Temporarily request a conservative numerical reference and report it.

    Enter before loading models or querying CUDA device properties. Math SDPA,
    full float32 matrix products, and deterministic-kernel requests isolate
    common GPU kernel differences; this does not change model/LoRA dtypes.
    Determinism is requested with warn_only=True: unsupported operations may
    still be nondeterministic and emit PyTorch warnings.

    cuBLAS workspace configuration is set only before PyTorch initializes CUDA.
    A context cannot retroactively configure existing CUDA handles. Process
    flags and the environment are restored on exit, including on exceptions;
    a CUDA context created inside the block itself cannot be uninitialized.
    These are process-wide settings; do not run unrelated work concurrently.
    """
    before = numerics_settings()
    report = {'enabled': bool(enabled), 'policy_version': POLICY_VERSION, 'before': before}
    if not enabled:
        report.update(effective=numerics_settings(), cublas_workspace_policy='unchanged', limitations=[])
        yield report
        return

    previous_workspace = os.environ.get(_WORKSPACE)
    workspace_changed = False
    limitations = [
        'Deterministic algorithms use warn_only=True; unsupported operations may remain nondeterministic. Inspect emitted PyTorch warnings.',
        'These settings do not prove backward correctness, select float32 model weights, or guarantee identical results across hardware and software versions.',
        'CUDA contexts or cuBLAS handles created inside this block persist after the original Python backend flags and environment are restored.',
    ]
    if before['cuda_initialized']:
        workspace_policy = 'unchanged_cuda_already_initialized'
        limitations.append('CUDA was already initialized: existing cuBLAS handle workspace settings are unverified, even if the environment contains an accepted value.')
    elif previous_workspace in _VALID_WORKSPACES:
        workspace_policy = 'retained_accepted_value_before_pytorch_cuda_initialization'
    else:
        os.environ[_WORKSPACE] = ':4096:8'
        workspace_changed = True
        workspace_policy = 'configured_before_pytorch_cuda_initialization'

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        with sdpa_kernel(SDPBackend.MATH):
            report.update(effective=numerics_settings(), cublas_workspace_policy=workspace_policy,
                          limitations=limitations)
            yield report
    finally:
        _restore_flags(before)
        if workspace_changed:
            if previous_workspace is None:
                os.environ.pop(_WORKSPACE, None)
            else:
                os.environ[_WORKSPACE] = previous_workspace


def run_with_numerics(cfg, stage, function, *args, output=None, **kwargs):
    """Execute one complete GPU stage under its saved configuration policy.

    Keep the context active through backward and optimizer updates, not merely
    model construction. Explicit stage wrappers also cover direct library calls
    and subprocess workers. Legacy false configurations retain ambient settings
    and their historical artifact layout.
    """
    enabled = getattr(cfg, 'strict_numerics', False)
    if type(enabled) is not bool:
        raise ValueError('strict_numerics must be a Boolean')
    root = Path(output if output is not None else cfg.output)
    with strict_numerics(enabled=enabled) as policy:
        record = dict(stage=stage, requested=enabled, precision=cfg.precision,
                      policy_version=POLICY_VERSION, policy=policy, status='running')
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        else:
            record['status'] = 'complete'
            return result
        finally:
            record['effective_at_exit'] = numerics_settings()
            # Never create an output directory for a rejected/invalid request.
            # Strict stage receipts are additional metadata, not integrity
            # hashes of model or data files.
            if enabled and root.is_dir():
                path = root / f'numerics-{stage}.json'
                temporary = path.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
                temporary.replace(path)
