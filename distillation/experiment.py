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
from .comparisons import data, rows, sha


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
def evaluate(cfg, samples=None, *, inputs=None, checkpoint=None, evaluation_data=None):
    from .models import PickScoreFeatures, StudentSampler, load_adapter
    from .prepare import load, sample_seed
    from .transport import Transport, preservation
    from .diagnostics import diversity, metric_reward_agreement
    from PIL import Image

    root = Path(cfg.output)
    source = Path(inputs) if inputs is not None else root
    comparisons = rows(source / 'data/comparisons.jsonl')
    bank = load(source / 'comparison-features.pt')
    geometry = load(source / 'geometry.pt')
    checkpoint = (Path(checkpoint) if checkpoint is not None else
                  Path((root / 'latest-checkpoint.txt').read_text().strip()))
    from .matched_evaluation import validate_inputs
    source_cfg, source_samples, contract = validate_inputs(source, checkpoint)
    if any(value != vars(source_cfg).get(key) for key, value in vars(cfg).items() if key != 'output'):
        raise ValueError('Evaluation configuration differs from the matched source settings')
    samples = source_samples if samples is None else samples
    if samples != source_samples:
        raise ValueError('Evaluation sample count differs from the matched source settings')
    write_json(root / "evaluation-contract.json", contract)
    seed_namespace = 'heldout-evaluation'
    if evaluation_data is not None:
        comparisons, bank = evaluation_data['comparisons'], evaluation_data['bank']
        seed_namespace = 'final-test-evaluation'
    student = StudentSampler(cfg)
    load_adapter(student, checkpoint)
    model = PickScoreFeatures(cfg)
    transport = Transport(cfg.epsilon, cfg.metric, cfg.local_metric_weight)
    independent = None
    if cfg.independent_model:
        from dataclasses import replace
        independent = PickScoreFeatures(replace(cfg, pickscore_model=cfg.independent_model,
            pickscore_processor=cfg.independent_model, pickscore_revision=cfg.independent_revision,
            processor_revision=cfg.independent_revision))
    u = geometry['U'].to('cuda')
    global_h = (geometry['U'].double().T @ geometry['H'].double() @ geometry['U'].double()).float().to('cuda')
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
        current, original = [], []
        independent_current, independent_original = [], []
        independent_text = independent.encode_text([row['prompt']]) if independent else None
        sample_rows = []
        for j in range(samples):
            seed = sample_seed(cfg.seed, seed_namespace, i, j)
            noise = student.noise(seed)
            with student.original():
                x0 = student.sample(noise, conditioning)
            x = student.sample(noise, conditioning)
            f0, f = model.encode_images(x0), model.encode_images(x)
            if independent:
                independent_current.append(independent.encode_images(x))
                independent_original.append(independent.encode_images(x0))
            current.append(f)
            original.append(f0)
            sample_rows.append(dict(seed=seed, original_pickscore=float(model.score(f0, text)),
                                    adapted_pickscore=float(model.score(f, text)),
                                    pixel_mse=float((x - x0).square().mean())))
            if len(values) < 4 and j == 0:
                for name, image in [('original', x0), ('adapted', x)]:
                    array = (image[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    Image.fromarray(array).save(preview / f'{i:04d}-{name}.png')
                (preview / f'{i:04d}-prompt.txt').write_text(row['prompt'] + '\n')
        f, f0 = torch.cat(current), torch.cat(original)
        target = bank['features'][i].to('cuda')
        geom = {'U': u, 'root': bank['roots'][i:i+1].to('cuda'), 'global_Hc': global_h}
        ids = torch.tensor([0], device='cuda')
        original_ot = float(transport(f0[None], target[None], geom, ids))
        adapted_ot = float(transport(f[None], target[None], geom, ids))
        gains = [s['adapted_pickscore'] - s['original_pickscore'] for s in sample_rows]
        result = dict(prompt_id=i, samples=sample_rows,
            original_pickscore=float(model.score(f0, text).mean()),
            adapted_pickscore=float(model.score(f, text).mean()),
            teacher_pickscore=float(bank['scores'][i].mean()),
            pickscore_gain=float(np.mean(gains)),
            pickscore_win_fraction=float(np.mean([1 if d > 0 else .5 if d == 0 else 0 for d in gains])),
            original_transport=original_ot, adapted_transport=adapted_ot,
            transport_improvement=original_ot-adapted_ot,
            preservation_squared=float(preservation(f, f0, u)),
            projected_drift_squared=float(((f - f0) @ u).square().sum(-1).mean()))
        result.update(student_diversity=diversity(f), original_diversity=diversity(f0), teacher_diversity=diversity(target),
                      metric_reward_agreement=metric_reward_agreement(torch.cat([f, f0, target]),
                          model.score(torch.cat([f, f0, target]), text), u, geom['root'][0]))
        if independent:
            independent_f, independent_f0 = torch.cat(independent_current), torch.cat(independent_original)
            result.update(independent_score_gain=float((independent.score(independent_f, independent_text) -
                          independent.score(independent_f0, independent_text)).mean()),
                          independent_diversity=diversity(independent_f),
                          original_independent_diversity=diversity(independent_f0))
        append(destination, result)
        values.append(result)
        print(f'EVALUATION {len(values)}', flush=True)
    metrics = ['original_pickscore', 'adapted_pickscore', 'teacher_pickscore', 'pickscore_gain',
               'pickscore_win_fraction', 'original_transport', 'adapted_transport',
               'transport_improvement', 'preservation_squared', 'projected_drift_squared']
    metrics += ['student_diversity', 'original_diversity', 'teacher_diversity']
    if independent:
        metrics += ['independent_score_gain', 'independent_diversity', 'original_independent_diversity']
    report = dict(scope=seed_namespace, independent_evaluator={'model': cfg.independent_model, 'revision': cfg.independent_revision},
                  heldout_prompts=len(values), samples_per_prompt=samples,
                  metrics={k: mean_ci([r[k] for r in values]) for k in metrics},
                  checkpoint=str(checkpoint),
                  comparison='Adapted and original SD1.5, identical prompt/noise/DDIM settings; held-out prompts were excluded from geometry and optimizer updates.',
                  uncertainty='2000 prompt-bootstrap replicates; paired differences; conditional on this trained adapter.',
                  limitations='PickScore win fraction is an automatic reward comparison, not human preference or independent reward evaluation. Evaluation OT uses fixed teacher/original anchors to define each local metric, with the training-fitted U fixed.')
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
        writer = csv.DictWriter(f, fieldnames=list(training[0]))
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
    ax[0].axvline(64, color='black', linestyle=':')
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


def execution_stages(stop_after=None):
    # Limit the plan itself, so a completed geometry marker cannot bypass a stop.
    return ('geometry',) if stop_after == 'geometry' else ('geometry', 'train', 'evaluate', 'report')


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
    if cfg.independent_model:
        requests += ((cfg.independent_model, cfg.independent_revision,
                      ["*.json", "*.txt", "tokenizer*", "vocab*", "merges.txt", "*.safetensors", "pytorch_model.bin"]),)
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
        if previous_request != requested:
            raise ValueError('Run settings changed; choose a new --output directory')
    else:
        write_json(request_file, requested)
    started = time.monotonic()
    write_json(root / 'status.json', {'status': 'running', 'stage': 'data'})
    try:
        manifest = data(root, args.train_pairs, args.eval_pairs, args.manifest, args.images,
                        seed=requested['config'].get('seed', 329), max_rows=args.max_rows,
                        allow_unlabeled=args.allow_unlabeled)
        config_path = root / 'resolved-config.json'
        if config_path.exists():
            cfg = Config.load(config_path)
            if cfg.comparison_manifest_sha256 != sha(manifest):
                raise ValueError('Dataset manifest changed')
        else:
            cfg = Config.load(args.config)
            cfg.output = str(root)
            cfg.prompts = str(root / 'train-prompts.jsonl')
            cfg.rank = 64
            cfg.teacher_source = 'cached_comparisons'
            cfg.teacher_model = 'cached SDXL-family image pairs'
            cfg.teacher_revision = sha(manifest)
            cfg.teacher_variant = None
            cfg.comparison_gradient = 'scalar_score'
            counts = {len(row["images"]) for row in rows(manifest)}
            if len(counts) != 1:
                raise ValueError("Use a uniform teacher sample count per prompt; no silent truncation")
            cfg.teacher_samples = cfg.teacher_batch = counts.pop()
            cfg.anchors_per_source = min(cfg.anchors_per_source, cfg.teacher_samples)
            cfg.gradient_steps = 8
            cfg.comparison_manifest_sha256 = sha(manifest)
            if args.updates is not None:
                cfg.updates = args.updates
            # CPU preparation resolves auto to fp16 and persists it. A later GPU
            # resume must preserve the precision used by the prepared protocol.
            use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            cfg.precision = ('bf16' if use_bf16 else 'fp16') if args.precision == 'auto' else args.precision
            from huggingface_hub import HfApi
            api = HfApi()
            for model, revision in [('student_model', 'student_revision'), ('pickscore_model', 'pickscore_revision'),
                                    ('pickscore_processor', 'processor_revision')]:
                setattr(cfg, revision, api.model_info(getattr(cfg, model), revision=getattr(cfg, revision)).sha)
            if cfg.independent_model:
                cfg.independent_revision = api.model_info(cfg.independent_model, revision=cfg.independent_revision or "main").sha
            Path(cfg.prompts).write_text(''.join(json.dumps({'prompt': r['prompt']})+'\n' for r in rows(manifest) if r['split']=='train'))
            write_json(config_path, cfg.to_dict())
            cfg = Config.load(config_path)
        print("RESOLVED_CONFIG " + json.dumps(cfg.to_dict(), sort_keys=True), flush=True)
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
        for stage in execution_stages(args.stop_after):
            marker = root / f'{stage}.complete'
            if marker.exists():
                continue
            write_json(root / 'status.json', {'status': 'running', 'stage': stage})
            command = [sys.executable, '-m', 'distillation.experiment', '--stage', stage,
                       '--config', str(config_path), '--output', str(root), '--eval-samples', str(args.eval_samples)]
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
            marker.touch()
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


def train_stage(cfg):
    from .train import train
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
        if step >= cfg.updates:
            return
    elif log.exists():
        log.rename(root / f'train-interrupted-{time.time_ns()}.jsonl')
    train(cfg, read_prompts(cfg.prompts), resume=resume)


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
    parser.add_argument('--eval-samples', type=int, default=4)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--max-rows', type=int, default=100000)
    parser.add_argument('--precision', choices=('auto', 'fp16', 'bf16', 'fp32'), default='auto')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Select/cache data and download pinned models without requiring a GPU')
    parser.add_argument('--stop-after', choices=('geometry',),
                        help='Stop after geometry so its report can be reviewed before training')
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
    if args.stage == 'all':
        run(args)
    else:
        cfg = Config.load(args.config)
        if args.stage == 'geometry':
            from .comparisons import build_geometry
            build_geometry(cfg)
        elif args.stage == 'train':
            train_stage(cfg)
        elif args.stage == 'evaluate':
            evaluate(cfg, args.eval_samples)
        else:
            report(cfg.output)


if __name__ == '__main__':
    main()
