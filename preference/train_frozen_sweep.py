"""One resumable learning-rate trial on a shared immutable SigLIP token cache."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
import torch.nn.functional as F

from common import dataset, predictions, save
from frozen_sweep_common import (FrozenCache, MANIFEST, MODEL_CONFIG, REVISION,
                                 atomic_json, make_head, pair_logits)


class Metrics:
    def __init__(self, out, config, *, online):
        self.out, self.run = out, None
        self.seq = sum(1 for _ in (out / 'metrics.jsonl').open()) if (out / 'metrics.jsonl').exists() else 0
        if online:
            try:
                import wandb
                os.environ['WANDB_API_KEY'] = (Path.home() / '.config/cs329h/wandb-api-key').read_text().strip()
                self.run = wandb.init(entity='egarcial-cmu', project='329h',
                    group=config.get('wandb_group', 'siglip2-10m-b128-e4-20261120'), id=config['wandb_run_id'], resume='allow',
                    name=config.get('wandb_name', config['name']), config=config, dir=str(out), save_code=False,
                    settings=wandb.Settings(console='off', init_timeout=45))
                self.seq = max(self.seq, self.run.step)
                self.run.define_metric('optimizer_step')
                for key in ('train/*', 'validation/*', 'train_fixed/*', 'optimizer/*', 'timing/*'):
                    self.run.define_metric(key, step_metric='optimizer_step')
                atomic_json(out / 'wandb-status.json', dict(connected=True, url=self.run.url, id=self.run.id))
            except Exception as error:
                atomic_json(out / 'wandb-status.json', dict(connected=False, error_type=type(error).__name__,
                    local_metrics_preserved=True))
                if config.get('wandb_required'):
                    raise RuntimeError('Required W&B connection failed; no optimizer updates started') from None

    def log(self, event, step, payload):
        record = dict(event_id=self.seq, event=event, optimizer_step=step,
                      utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **payload)
        with (self.out / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        if self.run is not None:
            try:
                self.run.log({k: v for k, v in record.items() if k not in ('event', 'utc', 'event_id')}, step=self.seq)
            except Exception as error:
                atomic_json(self.out / 'wandb-log-error.json', dict(event_id=self.seq, error_type=type(error).__name__))
        self.seq += 1

    def finish(self, status, summary):
        if self.run is not None:
            try:
                self.run.summary.update(dict(status=status, **summary))
                self.run.finish(exit_code=0 if status in ('complete', 'paused') else 1)
            except Exception as error:
                atomic_json(self.out / 'wandb-finish-error.json', dict(error_type=type(error).__name__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--trial', required=True)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--microbatch', type=int, default=8)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--stop-after', type=int)
    p.add_argument('--no-wandb', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    launch = json.loads((a.sweep / 'sweep.json').read_text())
    trial = next(t for t in launch['trials'] if t['name'] == a.trial)
    out = a.sweep / 'trials' / a.trial
    out.mkdir(parents=True, exist_ok=True)
    manifest = launch.get('manifest', MANIFEST)
    splits, sha = dataset(Path(launch.get('data_path', a.root / 'large-attention-v1/data')),
                          (launch.get('train_pairs', 60000), 6000, 2000))
    assert sha == manifest
    if a.smoke:
        # Include added comparisons as well as the parent cache in expanded smoke runs.
        smoke_train = splits['train'][:64] + splits['train'][-64:]
        splits = dict(train=smoke_train, validation=splits['validation'][1500:1516])
    # No test examples are scored by a trial, including during hyperparameter selection.
    fixed_ix = torch.randperm(len(splits['train']), generator=torch.Generator().manual_seed(20261119))[:2048]
    fixed_rows = [splits['train'][i] for i in fixed_ix.tolist()]
    cache = FrozenCache(a.root, launch.get('expansion_cache'))
    cache.validate_coverage(row for rows in splits.values() for row in rows)
    model_config = dict(MODEL_CONFIG, dropout=float(trial.get('dropout', MODEL_CONFIG['dropout'])))
    weight_decay = float(trial.get('weight_decay', .02))
    assert 0 <= model_config['dropout'] < 1
    assert math.isfinite(weight_decay) and weight_decay >= 0
    head = make_head(model_config=model_config)
    initial_path = a.sweep / trial.get('initial_checkpoint', 'initial.pt')
    init_sha = hashlib.sha256(initial_path.read_bytes()).hexdigest()
    assert init_sha == trial.get('initial_sha256', launch.get('initial_sha256'))
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    initial_config = initial['config']
    assert initial_config.get('model', initial_config) == MODEL_CONFIG
    assert initial.get('manifest', initial_config.get('manifest')) == trial.get('source_manifest', MANIFEST)
    head.load_state_dict(initial['head'])
    torch.set_rng_state(initial['rng'])
    config = dict(name=a.trial, wandb_run_id=trial['wandb_run_id'], model=model_config,
        parameters=sum(p.numel() for p in head.parameters()), seed=329,
        manifest=manifest, encoder_revision=REVISION, encoder_frozen=True,
        initial_sha256=init_sha, initialization=trial.get('initialization', 'same fresh head for all learning rates'),
        learning_rate=trial['learning_rate'], epochs=2 if a.smoke else int(launch['epochs']),
        batch_size=128, microbatch=a.microbatch, warmup_updates=1 if a.smoke else 100,
        lr_floor_fraction=.1, schedule='warmup then cosine over the configured epoch target',
        weight_decay=weight_decay, dropout=model_config['dropout'], gradient_clip_norm=1.,
        train_pairs=len(splits['train']), validation_pairs=len(splits['validation']),
        fixed_training_pairs=len(fixed_rows), fixed_training_seed=20261119,
        selection='lowest full validation BCE; test only after selecting the whole sweep',
        smoke=a.smoke)
    if 'wandb_group' in launch:
        config.update(wandb_group=launch['wandb_group'], wandb_required=launch.get('wandb_required', False),
            source_run_id=trial.get('source_run_id'), source_step=trial.get('source_step', 0),
            optimizer_initialization='source final optimizer' if trial.get('resume_optimizer') else 'fresh AdamW',
            data_order_seed=329, schedule_restarted_for_expanded_data=True)
    for key in ('wandb_name', 'regularization_phase'):
        if key in trial:
            config[key] = trial[key]
    assert config['parameters'] == 9925378
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in head.parameters() if p.ndim >= 2], weight_decay=weight_decay),
        dict(params=[p for p in head.parameters() if p.ndim < 2], weight_decay=0.)], lr=config['learning_rate'])
    if trial.get('resume_optimizer'):
        assert initial['step'] == trial['source_step']
        optimizer.load_state_dict(initial['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = config['learning_rate']
    del initial
    steps_epoch = math.ceil(len(splits['train']) / 128)
    max_steps = steps_epoch * config['epochs']
    step, best, best_step, last_eval, last_fixed, history = 0, float('inf'), None, -1, -1, []
    last_path = out / 'last.pt'
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        assert state['config'] == config
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        step, best, best_step, last_eval, last_fixed, history = [state[k] for k in
            ('step', 'best', 'best_step', 'last_eval', 'last_fixed', 'history')]
        del state
        # Preserve speculative log records from any hard interruption separately.
        log_path = out / 'metrics.jsonl'
        if log_path.exists():
            events = [json.loads(line) for line in log_path.read_text().splitlines()]
            ahead = [e for e in events if e['optimizer_step'] > step]
            if ahead:
                atomic_json(out / f'recovery-uncommitted-{time.time_ns()}.json', ahead)
                log_path.write_text(''.join(json.dumps(e) + '\n' for e in events if e['optimizer_step'] <= step))
    atomic_json(out / 'protocol.json', dict(config=config, execution_threads=a.threads, max_updates=max_steps))
    atomic_json(out / 'fixed-train-indices.json', fixed_ix.tolist())
    metrics = Metrics(out, config, online=not a.no_wandb and not a.smoke)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    deadline = float((a.sweep / 'deadline').read_text())

    def checkpoint(path, *, full=True, metric=None):
        state = dict(head=head.state_dict(), config=config, step=step, best=best,
                     best_step=best_step, last_eval=last_eval, last_fixed=last_fixed,
                     history=history, metric=metric)
        if full:
            state.update(optimizer=optimizer.state_dict(), rng=torch.get_rng_state())
        save(path, state)

    @torch.inference_mode()
    def evaluate(rows):
        head.eval()
        zs, ys = [], []
        tick = time.monotonic()
        for start in range(0, len(rows), a.microbatch):
            if stopping or time.time() >= deadline - 60:
                raise InterruptedError('Evaluation paused at deadline or stop request')
            z, y = pair_logits(head, cache, rows[start:start + a.microbatch])
            zs.append(z); ys.append(y)
        z, y = torch.cat(zs), torch.cat(ys)
        assert torch.isfinite(z).all()
        return dict(loss=float(F.binary_cross_entropy_with_logits(z, y)),
            accuracy=float(torch.where(z == 0, .5, ((z > 0) == y).float()).mean()),
            pairs=len(rows), seconds=time.monotonic() - tick), z

    def validation():
        nonlocal best, best_step, last_eval
        metric, z = evaluate(splits['validation'])
        last_eval = step
        history.append(dict(step=step, epoch=step / steps_epoch, validation=metric))
        if metric['loss'] < best:
            best, best_step = metric['loss'], step
            checkpoint(out / 'best.pt', full=False, metric=metric)
            predictions(out / 'best-validation.jsonl', splits['validation'], z, manifest)
        metrics.log('validation', step, dict(epoch=step / steps_epoch,
            **{f'validation/{k}': v for k, v in metric.items()},
            **{'validation/best_loss': best, 'validation/best_step': best_step}))
        atomic_json(out / 'curve.json', history)
        checkpoint(last_path)

    def fixed_training():
        nonlocal last_fixed
        metric, _ = evaluate(fixed_rows)
        last_fixed = step
        metrics.log('train_fixed', step, dict(epoch=step / steps_epoch,
            **{f'train_fixed/{k}': v for k, v in metric.items()}))
        checkpoint(last_path)

    status = 'paused'
    started = time.monotonic()
    try:
        if last_eval < 0 or (step % steps_epoch == 0 and last_eval != step):
            validation()
        if last_fixed < 0 or (step % steps_epoch == 0 and last_fixed != step):
            fixed_training()
        while step < max_steps and not stopping and time.time() < deadline - 300:
            epoch, offset = divmod(step, steps_epoch)
            order = torch.randperm(len(splits['train']), generator=torch.Generator().manual_seed(329 + epoch))
            for group in order.split(128)[offset:]:
                if stopping or time.time() >= deadline - 300:
                    break
                tick = time.monotonic()
                head.train()
                optimizer.zero_grad(set_to_none=True)
                progress = max(0., (step - config['warmup_updates']) / max(1, max_steps - config['warmup_updates']))
                lr = config['learning_rate'] * min(1., (step + 1) / config['warmup_updates']) * (.1 + .9 * (1 + math.cos(math.pi * progress)) / 2)
                for pg in optimizer.param_groups: pg['lr'] = lr
                total, correct = 0., 0.
                for ix in group.split(a.microbatch):
                    z, y = pair_logits(head, cache, [splits['train'][i] for i in ix.tolist()])
                    loss = F.binary_cross_entropy_with_logits(z, y)
                    (loss * len(ix) / len(group)).backward()
                    total += float(loss.detach()) * len(ix)
                    correct += float(torch.where(z.detach() == 0, .5, ((z.detach() > 0) == y).float()).sum())
                grad = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
                optimizer.step()
                step += 1
                entry = dict(epoch=step / steps_epoch, **{'train/loss': total / len(group),
                    'train/accuracy': correct / len(group), 'train/batch_pairs': len(group),
                    'optimizer/lr': lr, 'optimizer/gradient_norm': grad,
                    'timing/update_seconds': time.monotonic() - tick})
                metrics.log('train', step, entry)
                atomic_json(out / 'progress.json', dict(step=step, max_steps=max_steps, **entry))
                if step % 50 == 0 or a.smoke: checkpoint(last_path)
                if step % steps_epoch == 0:
                    validation()
                    fixed_training()
                    checkpoint(out / f'epoch-{step // steps_epoch:02d}.pt', full=False)
                elif step % steps_epoch == steps_epoch // 2:
                    fixed_training()
                if a.stop_after and step >= a.stop_after:
                    stopping = True
                    break
        if step == max_steps and last_eval == step:
            status = 'complete'
            (out / 'finished').touch()
    except InterruptedError:
        status = 'paused'
    except Exception:
        status = 'failed'
        raise
    finally:
        checkpoint(last_path)
        summary = dict(status=status, step=step, max_steps=max_steps, epoch=step / steps_epoch,
            best_step=best_step, best_validation_loss=best if math.isfinite(best) else None,
            seconds_this_session=time.monotonic() - started, test_evaluated=False)
        atomic_json(out / 'session-report.json', summary)
        metrics.finish(status, {k: v for k, v in summary.items() if k != 'status'})
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
