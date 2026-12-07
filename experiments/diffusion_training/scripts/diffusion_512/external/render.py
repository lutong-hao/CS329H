from pathlib import Path
import gc
import hashlib
import json
import os
import sys
import numpy as np
from PIL import Image
import torch
from distillation.config import Config
from distillation.integrity import verify_receipt
from distillation.models import PickScoreFeatures, StudentSampler
from distillation.numerics import strict_numerics
from distillation.prepare import sample_seed

BASE = Path(os.environ['PICK_512_ROOT']).expanduser().resolve()
ROOT = BASE / 'followups/external-preference-u150'
FOLLOW = BASE / 'followups'
CK = 'checkpoint-000150'
DPO = FOLLOW / 'diffusion-dpo-bank16'
ARGS = [
    ('sd15', None, BASE / 'evaluations/ot-pres1e-2' / CK, None),
    ('ot', BASE / 'runs/ot-pres1e-2' / CK, BASE / 'evaluations/ot-pres1e-2' / CK, 2),
    ('ot-lr2e5', FOLLOW / 'lr2e5-h200/run' / CK, FOLLOW / 'lr2e5-h200/evaluations' / CK, 2),
    ('ot-pres002', FOLLOW / 'pres002/run' / CK, FOLLOW / 'pres002/evaluations' / CK, 2),
    ('dpo-last2', DPO / 'run' / CK, DPO / 'evaluations/last2' / CK, 2),
    ('dpo-all10', DPO / 'run' / CK, DPO / 'evaluations/last2' / CK, 10),
]
EXCLUDED = {1000, 1002, 1003, 1008, 1028, 1031, 1033, 1036, 1085, 1132, 1134, 1171, 1196}


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def read(p):
    return json.loads(p.read_text())


def atomic(p, d):
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(d, indent=2) + '\n')
    os.replace(t, p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key(r):
    return (r['prompt_id'], r['seed_index'], r['model'])


def main():
    idx = int(sys.argv[1])
    shards = 6
    assert 0 <= idx < shards
    alltext = rows(BASE / 'inputs/data/comparisons.jsonl')
    eligible = [i for i, r in enumerate(alltext) if r['split'] == 'heldout' and i not in EXCLUDED]
    assert len(eligible) == 187
    ids = eligible[idx::shards]
    cfg = Config.load(BASE / 'inputs/resolved-config.json')
    assert (
        cfg.student_steps,
        cfg.lora_active_steps,
        cfg.student_resolution,
        cfg.precision,
        cfg.strict_numerics,
    ) == (10, 2, 512, 'fp32', True)
    assert 'A6000' in torch.cuda.get_device_name()
    stored = {}
    for dirname in ('qualitative-u150-five-prompts', 'qualitative-u150-prompt-search'):
        branch = FOLLOW / dirname
        if not (branch / 'manifest.json').exists():
            continue
        meta = read(branch / 'manifest.json')
        assert meta['update'] == 150 and meta['steps'] == 10
        for r in meta['images']:
            stored[key(r)] = (branch, r, meta)
    scorer = PickScoreFeatures(cfg)
    texts = {pid: scorer.encode_text([alltext[pid]['prompt']]) for pid in ids}
    output = []
    for name, ck, ev, active in ARGS:
        cfg.lora_active_steps = active
        student = StudentSampler(cfg)
        ckhash = None
        if ck:
            verify_receipt(
                ck,
                'checkpoint-integrity.json',
                required=('config.json', 'pytorch_lora_weights.safetensors'),
                allow_missing=False,
            )
            receipt = read(ck / 'checkpoint-integrity.json')
            assert receipt['step'] == 150
            ckhash = receipt['sha256']['pytorch_lora_weights.safetensors']
            weights_name = (ck / 'pytorch_lora_weights.safetensors').relative_to(BASE).as_posix()
            evidence = read(ev / 'evaluation-contract.json')['source_sha256']
            recorded = [
                digest
                for path, digest in evidence.items()
                if path == weights_name or path.endswith('/' + weights_name)
            ]
            if recorded != [ckhash]:
                raise ValueError(f'Checkpoint hash differs from evaluation for {name}')
            student.load_adapter(ck)
        archived = {r['prompt_id']: r for r in rows(ev / 'evaluation.jsonl')}
        for pid in ids:
            prompt = alltext[pid]['prompt']
            cond = student.conditioning(prompt)
            path = ROOT / 'bank' / str(pid)
            path.mkdir(mode=0o700, exist_ok=True, parents=True)
            for j in range(4):
                seed = sample_seed(cfg.seed, 'heldout-evaluation', pid, j)
                old = archived[pid]['samples'][j]
                assert old['seed'] == seed
                fn = path / f'{j + 1}-{name}.png'
                rec = fn.with_suffix('.json')
                if rec.is_file() and fn.is_file():
                    r = read(rec)
                    if (r['seed'], r['checkpoint_sha256'], r['png_sha256']) == (seed, ckhash, sha(fn)):
                        output.append(r)
                        continue
                cached = stored.get((pid, j + 1, name))
                if cached:
                    olddir, prior, meta = cached
                    assert prior['seed'] == seed and meta['prompts'][str(pid)] == prompt
                    if ck:
                        assert (
                            meta['checkpoints'][name]['sha256'] == ckhash
                            and meta['checkpoints'][name]['active_steps'] == active
                        )
                    with Image.open(olddir / prior['path']) as im:
                        array = np.array(im.convert('RGB'))
                    raw = prior['pickscore']
                else:
                    x = student.sample(student.noise(seed), cond)
                    raw = float(scorer.score(scorer.encode_images(x), texts[pid]))
                    array = (
                        (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    )
                assert array.shape == (512, 512, 3)
                if name != 'dpo-all10':
                    expected = old['original_pickscore' if name == 'sd15' else 'adapted_pickscore']
                    if abs(raw - expected) > 1e-4:
                        raise ValueError(f'Archive mismatch {pid} {j} {name} {raw - expected}')
                png_t = (
                    torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to('cuda', torch.float32)
                    / 255.0
                )
                png_score = float(scorer.score(scorer.encode_images(png_t), texts[pid]))
                png_tmp = fn.with_suffix('.tmp')
                Image.fromarray(array).save(png_tmp, format='PNG')
                os.replace(png_tmp, fn)
                r = dict(
                    prompt_id=pid,
                    seed_index=j + 1,
                    seed=seed,
                    model=name,
                    checkpoint_sha256=ckhash,
                    pickscore_raw=raw,
                    pickscore_png=png_score,
                    path=str(fn.relative_to(ROOT)),
                    png_sha256=sha(fn),
                )
                atomic(rec, r)
                output.append(r)
        del student
        gc.collect()
        torch.cuda.empty_cache()
        print('Finished arm', idx, name, len(output), flush=True)
    assert len(output) == len(ids) * 4 * len(ARGS) and len(set(map(key, output))) == len(output)
    atomic(
        ROOT / f'bank-{idx}.json', dict(shard=idx, ids=ids, excluded_ids=sorted(EXCLUDED), images=output)
    )


if __name__ == '__main__':
    with strict_numerics(True), torch.no_grad():
        main()
