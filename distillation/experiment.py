"""One command: cached comparisons -> rank-64 geometry -> SD1.5 training -> evaluation."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from .config import Config, read_prompts, write_json
from .comparisons import data, rows, sha, teacher_sample_count, teacher_sample_counts
from .teacher_bank import counts as teacher_counts


def append(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value) + '\n')


def mean_ci(values, seed=329):
    a = np.asarray(values, dtype=np.float64)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError('Need at least two finite prompt-level values')
    rng = np.random.default_rng(seed)
    samples = a[rng.integers(0, len(a), (2000, len(a)))].mean(1)
    return {'mean': float(a.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist()}


@torch.no_grad()
def evaluate(cfg, samples=2, *, inputs=None, checkpoint=None, match_source_lora_schedule=False):
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'evaluate', _evaluate, cfg, samples,
                             inputs=inputs, checkpoint=checkpoint, match_source_lora_schedule=match_source_lora_schedule)


def _evaluate(cfg, samples=2, *, inputs=None, checkpoint=None, match_source_lora_schedule=False):
    from .models import PickScoreFeatures, StudentSampler
    from .prepare import load, sample_seed
    from .transport import Transport, preservation
    from PIL import Image
    from .diagnostic_metrics import diversity, metric_reward_calibration
    from .matched_evaluation import validate_inputs

    root = Path(cfg.output)
    source = Path(inputs) if inputs is not None else root
    comparisons = rows(source / 'data/comparisons.jsonl')
    bank = load(source / 'comparison-features.pt')
    geometry = load(source / 'geometry.pt')
    checkpoint = (Path(checkpoint) if checkpoint is not None else
                  Path((root / 'latest-checkpoint.txt').read_text().strip()))
    source_cfg, expected_samples, contract = validate_inputs(source, checkpoint, match_source_lora_schedule=match_source_lora_schedule)
    if samples != expected_samples:
        raise ValueError('Evaluation sample count differs from the verified source request')
    for key in ('student_model', 'student_revision', 'student_variant', 'student_resolution',
                'student_steps', 'lora_active_steps', 'student_guidance', 'precision', 'strict_numerics', 'seed', 'epsilon',
                'pickscore_model', 'pickscore_revision', 'pickscore_processor', 'processor_revision'):
        if getattr(source_cfg, key) != getattr(cfg, key):
            raise ValueError(f'Evaluation settings differ from the verified source: {key}')
    write_json(root / 'evaluation-contract.json', contract)
    student = StudentSampler(cfg)
    # Diffusers cannot infer the checkpoint filename when HF_HUB_OFFLINE is set.
    student.pipe.load_lora_weights(
        str(checkpoint), weight_name='pytorch_lora_weights.safetensors',
        local_files_only=True, use_safetensors=True,
    )
    student.has_adapter = True
    model = PickScoreFeatures(cfg)
    target_counts = teacher_counts(bank, required=getattr(cfg, 'variable_teacher_samples', False))
    transport = Transport(cfg.epsilon)
    u = geometry['U'].to('cuda')
    values = []
    destination = root / 'evaluation.jsonl'
    destination.write_text('')
    preview = root / 'preview'
    preview.mkdir(exist_ok=True)
    for i, row in enumerate(comparisons):
        if row['split'] != 'heldout':
            continue
        text = model.encode_text([row['prompt']])
        conditioning = student.conditioning(row['prompt'])
        current, original, current_images, original_images = [], [], [], []
        sample_rows = []
        for j in range(samples):
            seed = sample_seed(cfg.seed, 'heldout-evaluation', i, j)
            noise = student.noise(seed)
            with student.original():
                x0 = student.sample(noise, conditioning)
            x = student.sample(noise, conditioning)
            f0, f = model.encode_images(x0), model.encode_images(x)
            current.append(f)
            original.append(f0)
            current_images.append(x.cpu())
            original_images.append(x0.cpu())
            sample_rows.append(dict(seed=seed, original_pickscore=float(model.score(f0, text)),
                                    adapted_pickscore=float(model.score(f, text)),
                                    pixel_mse=float((x - x0).square().mean())))
            if len(values) < 4 and j == 0:
                for name, image in [('original', x0), ('adapted', x)]:
                    array = (image[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    Image.fromarray(array).save(preview / f'{i:04d}-{name}.png')
                (preview / f'{i:04d}-prompt.txt').write_text(row['prompt'] + '\n')
        f, f0 = torch.cat(current), torch.cat(original)
        target_count = int(target_counts[i])
        target = bank['features'][i, :target_count].to('cuda')
        geom = {'U': u, 'root': bank['roots'][i:i+1].to('cuda')}
        ids = torch.tensor([0], device='cuda')
        original_ot = float(transport(f0[None], target[None], geom, ids))
        adapted_ot = float(transport(f[None], target[None], geom, ids))
        gains = [s['adapted_pickscore'] - s['original_pickscore'] for s in sample_rows]
        spreads = {'adapted': diversity(f, current_images, u),
                   'original': diversity(f0, original_images, u),
                   'teacher': diversity(target, U=u)}
        comparison_features = torch.cat([target, f0, f])
        metric_check = metric_reward_calibration(
            comparison_features, model.score(comparison_features, text), u, geom['root'][0], labels=(
                [f'teacher-{j}' for j in range(len(target))] +
                [f'original-{j}' for j in range(len(f0))] +
                [f'current-{j}' for j in range(len(f))]))
        del comparison_features
        result = dict(prompt_id=i, samples=sample_rows,
            original_pickscore=float(model.score(f0, text).mean()),
            adapted_pickscore=float(model.score(f, text).mean()),
            teacher_pickscore=float(bank['scores'][i, :target_count].mean()),
            teacher_samples=target_count, student_samples=samples,
            pickscore_gain=float(np.mean(gains)),
            pickscore_win_fraction=float(np.mean([1 if d > 0 else .5 if d == 0 else 0 for d in gains])),
            original_transport=original_ot, adapted_transport=adapted_ot,
            transport_improvement=original_ot-adapted_ot,
            preservation_squared=float(preservation(f, f0, u)),
            projected_drift_squared=float(((f - f0) @ u).square().sum(-1).mean()),
            full_feature_drift_squared=float((f - f0).square().sum(-1).mean()),
            paired_pixel_mse=float(np.mean([s['pixel_mse'] for s in sample_rows])),
            diversity=spreads,
            local_metric_reward_check=metric_check,
            adapted_diversity_squared=spreads['adapted']['feature_pairwise_squared_l2'],
            original_diversity_squared=spreads['original']['feature_pairwise_squared_l2'],
            teacher_diversity_squared=spreads['teacher']['feature_pairwise_squared_l2'],
            adapted_pixel_diversity=spreads['adapted']['pixel_pairwise_mse'],
            original_pixel_diversity=spreads['original']['pixel_pairwise_mse'])
        append(destination, result)
        values.append(result)
        print(f'EVALUATION {len(values)}', flush=True)
    metrics = ['original_pickscore', 'adapted_pickscore', 'teacher_pickscore', 'pickscore_gain',
               'pickscore_win_fraction', 'original_transport', 'adapted_transport',
               'transport_improvement', 'preservation_squared', 'projected_drift_squared',
               'full_feature_drift_squared', 'paired_pixel_mse',
               'adapted_diversity_squared', 'original_diversity_squared', 'teacher_diversity_squared',
               'adapted_pixel_diversity', 'original_pixel_diversity']
    report = dict(heldout_prompts=len(values), samples_per_prompt=samples,
                  metrics={k: mean_ci([r[k] for r in values]) for k in metrics},
                  checkpoint=str(checkpoint),
                  comparison='Adapted and original SD1.5, identical prompt/noise/DDIM settings; held-out prompts were excluded from global subspace fitting and optimizer updates. Local held-out metrics use their own frozen anchors.',
                  uncertainty='2000 prompt-bootstrap replicates; paired differences; conditional on this trained adapter.',
                  limitations='PickScore win fraction is an automatic reward comparison, not human preference or independent reward evaluation. Feature/pixel spread is descriptive diversity, not independent quality. Evaluation OT uses held-out anchors to define its metric, with the training-fitted U fixed.')
    for name, checksum in contract['source_sha256'].items():
        if sha(name) != checksum:
            raise ValueError('A frozen input or adapter changed during evaluation')
    write_json(root / 'evaluation-report.json', report)


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv

    root = Path(root)
    geometry = json.loads((root / 'geometry-report.json').read_text())
    evaluation = json.loads((root / 'evaluation-report.json').read_text())
    training = rows(root / 'train.jsonl')
    if not training:
        raise ValueError('No optimizer updates were recorded')
    with (root / 'training.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in training for k in row)))
        writer.writeheader()
        writer.writerows(training)
    summary = dict(status='complete', rank=geometry['rank'], geometry=geometry,
                   evaluation=evaluation, optimizer_updates=len(training),
                   last_training_update=training[-1],
                   maximum_training_cuda_gib=max(r['peak_cuda_gib'] for r in training),
                   recorded_update_seconds=sum(r['step_seconds'] for r in training))
    write_json(root / 'summary.json', summary)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ev = np.asarray(geometry['eigenvalues'])
    ax[0].plot(np.arange(1, len(ev)+1), np.cumsum(ev)/ev.sum())
    ax[0].axvline(geometry['rank'], color='black', linestyle=':')
    ax[0].set(xlim=(1, 256), ylim=(0, 1.02), title='Training gradient energy', xlabel='Directions retained')
    steps = [r['step'] for r in training]
    for key in ('loss', 'transport', 'preservation'):
        ax[1].plot(steps, [r[key] for r in training], label=key, alpha=.8)
    ax[1].set(title='Training objectives', xlabel='Optimizer update')
    ax[1].legend()
    ax[2].plot(steps, [r['pickscore_gain'] for r in training])
    ax[2].axhline(0, color='black', linestyle=':')
    ax[2].set(title='Training-sample PickScore gain', xlabel='Optimizer update')
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(root / f'metrics.{extension}', dpi=160)
    plt.close(fig)
    gain = evaluation['metrics']['pickscore_gain']
    (root / 'summary.md').write_text(
        '# Run summary\n\n'
        f'- Subspace rank: {geometry["rank"]}\n'
        f'- Train / held-out comparisons: {geometry["train_comparisons"]} / {geometry["heldout_comparisons"]}\n'
        f'- Training gradient energy retained: {geometry["retained_energy"]:.2%}\n'
        f'- Held-out gradient energy retained: {geometry["heldout_retained_energy"]:.2%}\n'
        f'- Optimizer updates: {len(training)}\n'
        f'- Held-out mean PickScore gain: {gain["mean"]:.4f}; 95% CI {gain["ci95"]}\n'
        '\nSee summary.json for all metrics and uncertainty definitions. Reward gain is not a human-quality result.\n')


def requested_settings(args):
    """Persist experiment settings, excluding execution boundaries and resume."""
    return dict(config=json.loads(args.config.read_text()), train_pairs=args.train_pairs,
                eval_pairs=args.eval_pairs, eval_samples=args.eval_samples, updates=args.updates,
                precision=args.precision, manifest=str(args.manifest.resolve()) if args.manifest else None,
                images=str(args.images.resolve()) if args.images else None, max_rows=args.max_rows,
                allow_unlabeled=args.allow_unlabeled)


def execution_stages(stop_after=None, stop_after_updates=None):
    # Limit the plan itself, so a completed geometry marker cannot bypass a stop.
    if stop_after == 'geometry':
        return ('geometry',)
    if stop_after_updates is not None:
        return ('geometry', 'train')
    return ('geometry', 'train', 'evaluate', 'report')


def student_cache_files(repo_files, variant):
    """Select a Diffusers SD1.5 snapshot without unrelated full checkpoints."""
    files = set(repo_files)
    selected = {name for name in files if name == 'model_index.json'
                or (name.endswith('.json') and '/' in name)
                or name.startswith(('tokenizer/', 'scheduler/', 'feature_extractor/'))}
    found_variant = False
    for component in ('unet', 'vae', 'text_encoder', 'safety_checker'):
        available = {name for name in files if name.startswith(component + '/')
                     and name.endswith('.safetensors')}
        if component == 'safety_checker' and not any(name.startswith(component + '/') for name in files):
            continue
        preferred = {name for name in available if variant and f'.{variant}' in Path(name).name}
        found_variant |= bool(preferred)
        # Diffusers may use default weights for components with no variant.
        default = {name for name in available if re.fullmatch(
            r'(?:diffusion_pytorch_model|model)(?:-\d+-of-\d+)?\.safetensors', Path(name).name)}
        weights = preferred or default
        if not weights:
            raise ValueError(f'No supported safetensors weights for student component {component}')
        selected.update(weights)
    if variant and not found_variant:
        raise ValueError(f'Student snapshot has no {variant!r} safetensors variant')
    if 'model_index.json' not in files:
        raise ValueError('Student snapshot is missing model_index.json')
    return sorted(selected)


def prepare_model_cache(cfg):
    """Download pinned model files on a CPU host without constructing models."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    student_files = api.list_repo_files(cfg.student_model, revision=cfg.student_revision)
    requests = (
        (cfg.student_model, cfg.student_revision, student_cache_files(student_files, cfg.student_variant)),
        # PickScore revisions can contain either safetensors or PyTorch weights.
        (cfg.pickscore_model, cfg.pickscore_revision,
         ['config.json', '*.safetensors', 'pytorch_model*.bin', '*.index.json']),
        (cfg.pickscore_processor, cfg.processor_revision,
         ['*.json', '*.txt', '*.model', 'tokenizer*', 'vocab*', 'merges.txt']),
    )
    snapshots = []
    for model, revision, patterns in requests:
        print(f'PREPARING MODEL CACHE: {model}@{revision}', flush=True)
        cached = snapshot_download(repo_id=model, revision=revision,
                                   allow_patterns=patterns, max_workers=1)
        snapshots.append(dict(model=model, revision=revision, snapshot=str(cached)))
    return snapshots


def run(args):
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU runtime and install a matching PyTorch build before running.')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    requested = requested_settings(args)
    request_file = root / 'request.json'
    if request_file.exists():
        if not args.resume:
            raise ValueError('Output already exists; use --resume or a new --output directory')
        previous_request = json.loads(request_file.read_text())
        previous_request.setdefault('allow_unlabeled', False)
        normalized_previous, normalized_requested = dict(previous_request), dict(requested)
        normalized_previous['config'] = dict(previous_request['config'],
            strict_numerics=previous_request['config'].get('strict_numerics', False))
        normalized_requested['config'] = dict(requested['config'],
            strict_numerics=requested['config'].get('strict_numerics', False))
        for config in (normalized_previous['config'], normalized_requested['config']):
            for key, default in dict(variable_teacher_samples=False, min_teacher_samples=2,
                                     geometry_anchor_total=64, ot_sample_policy='fixed',
                                     teacher_image_policy='native').items():
                config.setdefault(key, default)
        if normalized_previous != normalized_requested:
            raise ValueError('Run settings changed; choose a new --output directory')
    else:
        write_json(request_file, requested)
    started = time.monotonic()
    write_json(root / 'status.json', {'status': 'running', 'stage': 'data'})
    try:
        variable_options = {}
        if requested['config'].get('variable_teacher_samples', False):
            variable_options = dict(variable_teacher_samples=True,
                teacher_samples=requested['config']['teacher_samples'],
                min_teacher_samples=requested['config'].get('min_teacher_samples', 2))
        manifest = data(root, args.train_pairs, args.eval_pairs, args.manifest, args.images,
                        seed=requested['config'].get('seed', 329), max_rows=args.max_rows,
                        allow_unlabeled=args.allow_unlabeled, **variable_options)
        config_path = root / 'resolved-config.json'
        if config_path.exists():
            cfg = Config.load(config_path)
            if cfg.comparison_manifest_sha256 != sha(manifest):
                raise ValueError('Dataset manifest changed')
        else:
            cfg = Config.load(args.config)
            cfg.output = str(root)
            cfg.prompts = str(root / 'train-prompts.jsonl')
            cfg.teacher_source = 'cached_comparisons'
            cfg.teacher_model = 'cached SDXL-family image sets'
            cfg.teacher_revision = sha(manifest)
            cfg.teacher_variant = None
            cfg.comparison_gradient = 'scalar_score'
            if getattr(cfg, 'variable_teacher_samples', False):
                teacher_sample_counts(manifest, getattr(cfg, 'min_teacher_samples', 2), cfg.teacher_samples)
            else:
                cfg.teacher_samples = teacher_sample_count(manifest)
            cfg.teacher_batch = requested['config'].get('teacher_batch', cfg.teacher_samples)
            cfg.anchors_per_source = requested['config'].get('anchors_per_source', min(4, cfg.teacher_samples))
            cfg.comparison_manifest_sha256 = sha(manifest)
            if args.updates is not None:
                cfg.updates = args.updates
            # CPU preparation resolves auto to fp16 and persists it. A later GPU
            # resume must preserve the precision used by the prepared protocol.
            use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            if args.precision != 'auto':
                cfg.precision = args.precision
            elif not cfg.strict_numerics:
                cfg.precision = 'bf16' if use_bf16 else 'fp16'
            # An explicit strict preset preserves its saved precision under
            # "auto"; never silently turn its fp32 reference into fp16/bf16.
            from huggingface_hub import HfApi
            api = HfApi()
            for model, revision in [('student_model', 'student_revision'), ('pickscore_model', 'pickscore_revision'),
                                    ('pickscore_processor', 'processor_revision')]:
                setattr(cfg, revision, api.model_info(getattr(cfg, model), revision=getattr(cfg, revision)).sha)
            Path(cfg.prompts).write_text(''.join(json.dumps({'prompt': r['prompt']})+'\n' for r in rows(manifest) if r['split']=='train'))
            write_json(config_path, cfg.to_dict())
            cfg = Config.load(config_path)
        print('RESOLVED SETTINGS ' + json.dumps({key: getattr(cfg, key) for key in (
            'student_resolution', 'student_steps', 'gradient_steps', 'precision', 'strict_numerics',
            'activation_checkpointing', 'teacher_samples', 'teacher_batch', 'student_batch',
            'geometry_anchors', 'anchors_per_source', 'rank', 'learning_rate',
            'preservation_weight', 'max_grad_norm', 'accumulation_steps', 'prompt_sampling', 'updates')}), flush=True)
        if getattr(cfg, 'variable_teacher_samples', False):
            print('VARIABLE OT SETTINGS ' + json.dumps(dict(
                ot_sample_policy=cfg.ot_sample_policy, teacher_capacity=cfg.teacher_samples,
                actual_teacher_counts=sorted(set(teacher_sample_counts(manifest))),
                evaluation_student_samples=args.eval_samples,
                prompt_weighting='equal weight per prompt, averaged across accumulation steps')), flush=True)
        stop_after_updates = getattr(args, 'stop_after_updates', None)
        if stop_after_updates is not None:
            from .train import training_stop_step
            training_stop_step(cfg, stop_after_updates)
        if args.prepare_only:
            write_json(root / 'status.json', {'status': 'running', 'stage': 'model-cache'})
            snapshots = prepare_model_cache(cfg)
            write_json(root / 'prepared-models.json', snapshots)
            write_json(root / 'status.json', dict(status='prepared', precision=cfg.precision,
                       seconds_this_invocation=time.monotonic()-started))
            print(f'PREPARED: {config_path} (precision={cfg.precision}); resume inside a GPU allocation.', flush=True)
            return
        environment = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                           gpu_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                           packages={name: importlib.metadata.version(name) for name in
                                     ('diffusers', 'transformers', 'peft', 'geomloss', 'datasets')})
        write_json(root / 'environment.json', environment)
        # Each stage releases its model/GPU allocations on process exit.
        for stage in execution_stages(args.stop_after, stop_after_updates):
            marker = root / f'{stage}.complete'
            if marker.exists():
                continue
            write_json(root / 'status.json', {'status': 'running', 'stage': stage})
            command = [sys.executable, '-m', 'distillation.experiment', '--stage', stage,
                       '--config', str(config_path), '--output', str(root), '--eval-samples', str(args.eval_samples)]
            if stage == 'train' and stop_after_updates is not None:
                command += ['--stop-after-updates', str(stop_after_updates)]
            stage_started = time.monotonic()
            with (root / f'{stage}.log').open('a') as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise
            append(root / 'stages.jsonl', dict(stage=stage, seconds=time.monotonic()-stage_started, exit_code=code))
            if code:
                raise RuntimeError(f'{stage} failed; see {root / (stage + ".log")}')
            if stage != 'train' or stop_after_updates is None:
                marker.touch()
        if stop_after_updates is not None:
            write_json(root / 'status.json', dict(status='benchmark_complete',
                       stop_after_updates=stop_after_updates, configured_updates=cfg.updates,
                       seconds_this_invocation=time.monotonic()-started))
            print(f'BENCHMARK COMPLETE at absolute update {stop_after_updates}; resume without --stop-after-updates to finish training.', flush=True)
            return
        if args.stop_after == 'geometry':
            write_json(root / 'status.json', dict(status='ready_for_training',
                       seconds_this_invocation=time.monotonic()-started))
            print(f'GEOMETRY COMPLETE: {root / "geometry-report.json"}; resume without --stop-after to train.', flush=True)
            return
        write_json(root / 'status.json', {'status': 'complete', 'seconds_this_invocation': time.monotonic()-started})
        print(f'COMPLETE: {root / "summary.md"}', flush=True)
    except BaseException as exc:
        write_json(root / 'status.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc()))
        raise


def train_stage(cfg, stop_after_updates=None):
    from .train import train, training_stop_step
    stop_step = training_stop_step(cfg, stop_after_updates)
    root = Path(cfg.output)
    latest = root / 'latest-checkpoint.txt'
    resume = latest.read_text().strip() if latest.exists() else None
    log = root / 'train.jsonl'
    if resume:
        state = torch.load(Path(resume) / 'training-state.pt', map_location='cpu', weights_only=True)
        step = state['step']
        del state
        if log.exists():
            records = rows(log)
            if any(r['step'] > step for r in records):
                backup = root / f'train-interrupted-{time.time_ns()}.jsonl'
                log.rename(backup)
                log.write_text(''.join(json.dumps(r)+'\n' for r in records if r['step'] <= step))
        if step >= stop_step:
            return
    elif log.exists():
        log.rename(root / f'train-interrupted-{time.time_ns()}.jsonl')
    options = {} if stop_after_updates is None else {'stop_after_updates': stop_after_updates}
    train(cfg, read_prompts(cfg.prompts), resume=resume, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('distillation/configs/comparison64.json'))
    parser.add_argument('--output', type=Path, default=Path('output/comparison64'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--images', type=Path)
    parser.add_argument('--allow-unlabeled', action='store_true',
                        help='Allow a local manifest of image pairs without human preference labels')
    parser.add_argument('--train-pairs', type=int, default=512)
    parser.add_argument('--eval-pairs', type=int, default=128)
    parser.add_argument('--eval-samples', type=int, default=2)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--max-rows', type=int, default=100000)
    parser.add_argument('--precision', choices=('auto', 'fp16', 'bf16', 'fp32'), default='auto')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Select/cache data and download pinned models without requiring a GPU')
    parser.add_argument('--stop-after', choices=('geometry',),
                        help='Stop after geometry so its report can be reviewed before training')
    parser.add_argument('--stop-after-updates', type=int,
                        help='Stop training at this absolute optimizer step and save a resumable checkpoint without changing configured updates or marking full training complete')
    parser.add_argument('--stage', choices=('all', 'geometry', 'train', 'evaluate', 'report'), default='all', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_pairs < 64 or args.eval_pairs < 8 or args.eval_samples < 2 or args.max_rows < 1:
        parser.error('Need >=64 train pairs, >=8 held-out pairs, >=2 evaluation samples and a positive scan limit')
    if args.updates is not None and args.updates < 1:
        parser.error('--updates must be positive')
    if args.manifest and not args.images:
        parser.error('--images is required with --manifest')
    if args.allow_unlabeled and not args.manifest:
        parser.error('--allow-unlabeled requires --manifest')
    if args.stage != 'all' and (args.prepare_only or args.stop_after):
        parser.error('--prepare-only and --stop-after apply to the complete workflow only')
    if args.stop_after_updates is not None and (
            args.stage not in ('all', 'train') or args.stop_after_updates < 1 or args.prepare_only or args.stop_after):
        parser.error('--stop-after-updates requires all/train stage, a positive absolute update count, and no --prepare-only/--stop-after')
    if args.stage == 'all':
        run(args)
    else:
        cfg = Config.load(args.config)
        if args.stage == 'geometry':
            from .comparisons import build_geometry
            build_geometry(cfg)
        elif args.stage == 'train':
            train_stage(cfg, stop_after_updates=args.stop_after_updates)
        elif args.stage == 'evaluate':
            evaluate(cfg, args.eval_samples)
        else:
            report(cfg.output)


if __name__ == '__main__':
    main()
