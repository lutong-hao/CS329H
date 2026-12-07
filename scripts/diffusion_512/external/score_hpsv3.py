"""Score complete, matched 150-update render banks using the official HPSv3 inference code."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch
import yaml
from hpsv3 import HPSv3RewardInferencer

MODELS = ('sd15', 'ot', 'ot-lr2e5', 'ot-pres002', 'dpo-last2', 'dpo-all10')
HPS_REV = '4f81e3e09edd82fe3c5f636444c721b592a735ca'
QWEN_REV = 'eed13092ef92e448dd6875b2a00151bd3f7db0ac'
CODE_REV = 'bd0c5fcb5f587617b0169c07222ab78d01e2f3c2'


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def get_model(root):
    paths = read(root / 'weight-paths.json')
    hp = Path(paths['MizzenAI/HPSv3'])
    qwen = Path(paths['Qwen/Qwen2-VL-7B-Instruct'])
    assert hp.name == HPS_REV and qwen.name == QWEN_REV
    repo = root / 'setup/HPSv3'
    assert (
        subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        == CODE_REV
    )
    cfg = yaml.safe_load((repo / 'hpsv3/config/HPSv3_7B.yaml').read_text())
    cfg.update(
        model_name_or_path=str(qwen),
        disable_flash_attn2=True,
        output_dir=str(root / 'setup/model-output'),
    )
    target = root / 'setup' / f'inference-{os.getpid()}.yaml'
    target.write_text(yaml.safe_dump(cfg))
    return HPSv3RewardInferencer(
        config_path=str(target), checkpoint_path=str(hp / 'HPSv3.safetensors'), device='cuda'
    )


def scores(model, inputs, prompt):
    values = model.reward([prompt] * len(inputs), image_paths=[str(p) for p in inputs])
    if values.ndim != 2 or values.shape != (len(inputs), 2) or not torch.isfinite(values).all():
        raise ValueError(f'Unexpected HPSv3 output: {values.shape}')
    return values[:, 0].float().cpu().tolist()


def smoke(root, model):
    if not torch.cuda.is_bf16_supported():
        raise ValueError('The official checkpoint uses bfloat16')
    pid = 1009
    manifest = root.parents[1] / 'inputs/data/comparisons.jsonl'
    row = next(r for r in map(json.loads, manifest.read_text().splitlines()) if r['prompt_id'] == pid)
    prompt = row['prompt']
    files = [root / 'bank' / str(pid) / f'1-{name}.png' for name in MODELS]
    std = scores(model, files, prompt)
    reverse = scores(model, files[::-1], prompt)[::-1]
    duplicates = scores(model, [files[0]] * len(files), prompt)
    error = max(abs(a - b) for a, b in zip(std, reverse))
    duplicate_range = max(duplicates) - min(duplicates)
    result = dict(
        device=torch.cuda.get_device_name(0),
        code_sha=CODE_REV,
        hps_sha=HPS_REV,
        qwen_sha=QWEN_REV,
        score='HPSv3 mu, first of two logits',
        attention='SDPA',
        batch_size=6,
        forward=std,
        reordered=reverse,
        duplicate_spread=duplicate_range,
        reorder_max_abs=error,
    )
    print('HPSv3 calibration', json.dumps(result), flush=True)
    if max(std) == min(std):
        raise ValueError('All six visibly different calibration images received the same score')
    if max(error, duplicate_range) > 1e-4:
        raise ValueError(
            'Score depends on batch position; evaluate samples individually before publication'
        )
    atomic(root / 'hpsv3-smoke.json', result)
    return result


def run(root, model, shards):
    inputrows = [
        json.loads(s)
        for s in (root.parents[1] / 'inputs/data/comparisons.jsonl').read_text().splitlines()
        if s
    ]
    sample_dir = root / 'hps-samples'
    sample_dir.mkdir(exist_ok=True)
    verified = set()
    for shard in shards:
        bank = read(root / f'bank-{shard}.json')
        grouped = collections.defaultdict(dict)
        for r in bank['images']:
            key = (r['prompt_id'], r['seed_index'])
            if r['model'] in grouped[key]:
                raise ValueError('Duplicate arm')
            grouped[key][r['model']] = r
        for (pid, index), arms in sorted(grouped.items()):
            assert inputrows[pid]['split'] == 'heldout' and set(arms) == set(MODELS)
            assert len({r['seed'] for r in arms.values()}) == 1
            dest = sample_dir / f'{pid}-{index}.json'
            files = [root / arms[name]['path'] for name in MODELS]
            sums = [digest(f) for f in files]
            assert sums == [arms[name]['png_sha256'] for name in MODELS]
            old = read(dest) if dest.is_file() else {}
            if (
                old.get('hashes') == sums
                and old.get('hps_sha') == HPS_REV
                and old.get('code_sha') == CODE_REV
            ):
                values = [old['models'][name]['hpsv3'] for name in MODELS]
                assert all(torch.isfinite(torch.tensor(values)))
            else:
                values = scores(model, files, inputrows[pid]['prompt'])
                result = dict(
                    prompt_id=pid,
                    seed_index=index,
                    seed=arms['sd15']['seed'],
                    hps_sha=HPS_REV,
                    code_sha=CODE_REV,
                    hashes=sums,
                    models={
                        name: dict(
                            hpsv3=value,
                            pickscore_png=arms[name]['pickscore_png'],
                            pickscore_raw=arms[name]['pickscore_raw'],
                        )
                        for name, value in zip(MODELS, values)
                    },
                )
                atomic(dest, result)
            if (pid, index) in verified:
                raise ValueError('Shards overlap')
            verified.add((pid, index))
            if len(verified) % 40 == 0:
                print('Scored', len(verified), 'prompt-seed pairs', flush=True)
        print('Completed shard', shard, len(verified), flush=True)
    if set(shards) != set(range(6)):
        expected = sum(len(read(root / f'bank-{shard}.json')['ids']) * 4 for shard in shards)
        assert len(verified) == expected
        print('Verified initial pairs', len(verified), flush=True)
        return
    assert len(verified) == 187 * 4
    atomic(
        root / 'hpsv3-complete.json',
        dict(
            status='complete',
            pairs=len(verified),
            arms=MODELS,
            device=torch.cuda.get_device_name(0),
            hps_sha=HPS_REV,
            qwen_sha=QWEN_REV,
            code_sha=CODE_REV,
        ),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--shards', type=int, nargs='+', choices=range(6), default=list(range(6)))
    args = parser.parse_args()
    root = args.run_dir.resolve()
    model = get_model(root)
    smoke(root, model)
    if not args.smoke_only:
        run(root, model, args.shards)
