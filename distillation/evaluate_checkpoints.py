"""Resume matched development evaluation at saved checkpoint intervals.

Each checkpoint is evaluated in an isolated subprocess with the same source
prompts, seeds and inference settings. Existing results are reused only after
both their input contract and output hashes have been verified.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from .config import Config, write_json
from .integrity import digest, verify_receipt
from .matched_evaluation import compare_records, read_rows, validate_inputs
from .public_banks import atomic_json


def checkpoint_paths(run, every=None, steps=None):
    run = Path(run).resolve()
    cfg = Config.load(run / 'train-config.json')
    every = cfg.checkpoint_every if every is None else every
    if type(every) is not int or every < 1:
        raise ValueError('Checkpoint interval must be a positive integer')
    if steps is not None:
        if (not steps or any(type(step) is not int or not 1 <= step <= cfg.updates for step in steps)
                or len(set(steps)) != len(steps)):
            raise ValueError('Explicit checkpoint steps must be unique positive integers within the training budget')
        steps = set(steps)
    result = []
    for path in run.glob('checkpoint-*'):
        match = re.fullmatch(r'checkpoint-(\d+)', path.name)
        if match is None or not path.is_dir():
            continue
        step = int(match.group(1))
        if steps is not None:
            if step not in steps:
                continue
        elif step <= 0 or step > cfg.updates or (step % every and step != cfg.updates):
            continue
        # A directory appearing while a checkpoint is being written must not
        # be accepted as complete, even if its safetensors already exists.
        verify_receipt(path, 'checkpoint-integrity.json', required=(
            'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'), allow_missing=False)
        receipt = json.loads((path / 'checkpoint-integrity.json').read_text())
        if receipt.get('step') is not None and receipt['step'] != step:
            raise ValueError('Checkpoint directory and receipt step differ')
        result.append((step, path))
    if steps is not None and {step for step, _ in result} != steps:
        raise ValueError('One or more explicitly requested checkpoints are missing')
    if not result:
        raise ValueError('No complete checkpoints at the requested interval or final step')
    return sorted(result)


def verified_evaluation(output, contract, *, require_receipt=True):
    """Validate result shape and pair identity before recording or reusing it."""
    output = Path(output)
    status = json.loads((output / 'status.json').read_text())
    if status.get('status') != 'complete':
        raise ValueError('Existing checkpoint evaluation is incomplete; preserve it and use a fresh --output root')
    if json.loads((output / 'evaluation-contract.json').read_text()) != contract:
        raise ValueError('Existing checkpoint evaluation has a different input contract')
    if require_receipt:
        verify_receipt(output, 'evaluation-integrity.json', required=(
            'evaluation.jsonl', 'evaluation-report.json', 'evaluation-contract.json', 'status.json'),
            allow_missing=False)
    report = json.loads((output / 'evaluation-report.json').read_text())
    rows = read_rows(output / 'evaluation.jsonl')
    if (report['heldout_prompts'] != contract['heldout_prompts']
            or report['samples_per_prompt'] != contract['samples_per_prompt']
            or len(rows) != contract['heldout_prompts']
            or any(len(row['samples']) != contract['samples_per_prompt'] for row in rows)):
        raise ValueError('Checkpoint evaluation has incorrect prompt or sample counts')
    # Self-pairing checks duplicate IDs, missing samples and non-finite scores.
    compare_records(rows, rows)
    source_rows = read_rows(Path(contract['source']) / 'data/comparisons.jsonl')
    from .prepare import sample_seed
    expected_ids = [row['prompt_id'] for row in source_rows if row['split'] == 'heldout']
    if [row['prompt_id'] for row in rows] != expected_ids:
        raise ValueError('Checkpoint evaluation has different held-out prompt IDs')
    for row in rows:
        expected_seeds = [sample_seed(contract['generation']['seed'], 'heldout-evaluation',
                                      row['prompt_id'], j) for j in range(contract['samples_per_prompt'])]
        if [sample['seed'] for sample in row['samples']] != expected_seeds:
            raise ValueError('Checkpoint evaluation has different sample seeds')
    return report


def run(args):
    source, training, output = (Path(p).resolve() for p in (args.source, args.run, args.output))
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (source, training)):
        raise ValueError('Trajectory output must be separate from source and training directories')
    explicit_steps = getattr(args, 'steps', None)
    required_steps = explicit_steps
    through = getattr(args, 'through_step', None)
    if through is not None:
        cfg = Config.load(training / 'train-config.json')
        interval = cfg.checkpoint_every if args.every is None else args.every
        if (explicit_steps is not None or type(interval) is not int or interval < 1 or
                type(through) is not int or not 1 <= through <= cfg.updates or
                (through % interval and through != cfg.updates)):
            raise ValueError('through-step must be a scheduled checkpoint or the final update')
        required_steps = sorted(set(range(interval, through + 1, interval)) | {through})
    selected = checkpoint_paths(training, args.every, required_steps)
    request = dict(source=str(source), run=str(training), every=args.every,
                   evaluation='fixed shared development prompts/noise, one output per checkpoint')
    source_schedule = getattr(args, 'match_source_lora_schedule', False)
    if source_schedule:
        request['adapter_schedule_policy'] = 'frozen_source'
    if explicit_steps is not None:
        request['steps'] = sorted(explicit_steps)
    output.mkdir(parents=True, exist_ok=True)
    request_path = output / 'trajectory-request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError('Trajectory request changed; use a fresh output directory')
    write_json(request_path, request)
    trajectory = output / 'trajectory.json'
    if through is not None and trajectory.exists():
        published = json.loads(trajectory.read_text()).get('evaluations', [])
        if any(item['step'] > through for item in published):
            raise ValueError('A later checkpoint has already been evaluated')
    summaries = []
    reference_rows = None
    for step, checkpoint in selected:
        _, _, contract = validate_inputs(source, checkpoint, match_source_lora_schedule=source_schedule)
        destination = output / checkpoint.name
        if destination.exists() and getattr(args, 'retry_incomplete', False):
            saved_contract = destination / 'evaluation-contract.json'
            saved_status = destination / 'status.json'
            receipt = destination / 'evaluation-integrity.json'
            if saved_contract.exists() and json.loads(saved_contract.read_text()) != contract:
                raise ValueError('Existing checkpoint evaluation has a different input contract')
            complete = (saved_status.exists()
                        and json.loads(saved_status.read_text()).get('status') == 'complete')
            if not complete or not receipt.exists():
                # Keep failed/interrupted evidence; never erase an unverified
                # output or accept it merely because a report exists.
                archive = output / f'{checkpoint.name}.incomplete-{time.time_ns()}'
                destination.rename(archive)
                print(f'PRESERVED INCOMPLETE EVALUATION {archive.name}', flush=True)
        if destination.exists():
            report = verified_evaluation(destination, contract)
            print(f'VERIFIED EXISTING EVALUATION {checkpoint.name}', flush=True)
        else:
            command = [sys.executable, '-m', 'distillation.matched_evaluation',
                       '--source', str(source), '--adapter', str(checkpoint), '--output', str(destination)]
            if source_schedule:
                command.append('--match-source-lora-schedule')
            subprocess.run(command, check=True)
            # Verify inputs again after GPU execution before signing outputs.
            _, _, after = validate_inputs(source, checkpoint, match_source_lora_schedule=source_schedule)
            if after != contract:
                raise ValueError('Checkpoint evaluation inputs changed during execution')
            report = verified_evaluation(destination, contract, require_receipt=False)
            write_json(destination / 'evaluation-integrity.json', {'sha256': {
                name: digest(destination / name) for name in (
                    'evaluation.jsonl', 'evaluation-report.json', 'evaluation-contract.json', 'status.json')}})
        current_rows = read_rows(destination / 'evaluation.jsonl')
        if reference_rows is None:
            reference_rows = current_rows
        pairing = compare_records(current_rows, reference_rows)
        if not pairing['original_scores_within_tolerance']:
            raise ValueError('Original-student scores changed across checkpoint evaluations')
        summaries.append(dict(step=step, checkpoint=str(checkpoint), output=str(destination),
                              metrics=report['metrics'], pairing_with_first=pairing))
        if through is None:
            atomic_json(trajectory, dict(status='running', evaluations=summaries,
                interpretation='Development trajectory conditional on this training seed; checkpoint selection requires an untouched final test.'))
    complete = through is None or through == cfg.updates
    atomic_json(trajectory, dict(status='complete' if complete else 'running', evaluations=summaries,
        interpretation='Development trajectory conditional on this training seed; checkpoint selection requires an untouched final test.'))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Frozen prepared data/geometry source')
    parser.add_argument('--run', type=Path, required=True, help='Completed training run with checkpoint directories')
    parser.add_argument('--output', type=Path, required=True, help='Separate sibling directory for trajectory evaluations')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--every', type=int, help='Defaults to saved checkpoint_every; always include final checkpoint')
    parser.add_argument('--through-step', type=int, help='Evaluate scheduled checkpoints up to this completed update while training continues')
    selection.add_argument('--steps', type=int, nargs='+', help='Evaluate only these saved steps, e.g. --steps 20 for runtime calibration')
    parser.add_argument('--match-source-lora-schedule', action='store_true',
                        help='Apply the frozen source schedule to verified DPO weights at each checkpoint')
    parser.add_argument('--retry-incomplete', action='store_true',
                        help='Preserve failed/unsealed attempts under new names and rerun them; verified outputs are reused')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
