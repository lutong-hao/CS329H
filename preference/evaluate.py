"""Score aligned test predictions, calibrating only on the validation split."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from common import dataset


def load_logits(folder, model, split, rows, signature):
    records = [json.loads(line) for line in (folder / f"{model}-{split}.jsonl").read_text().splitlines()]
    if [r["pair_id"] for r in records] != [r["pair_id"] for r in rows] or any(r["manifest"] != signature for r in records):
        raise ValueError(f"Prediction mismatch for {model}/{split}")
    z = np.array([r["logit"] for r in records])
    if not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    return z


def nll(z, y):
    return np.logaddexp(0, (1 - 2*y)*z).mean()


def ece(z, labels):
    p = expit(z)
    bins = np.minimum((10*p).astype(int), 9)
    return sum(abs((p[bins == i] - labels[bins == i]).sum()) for i in range(10))/len(p)


def bootstrap(rows, correct):
    _, group = np.unique([r["prompt_key"] for r in rows], return_inverse=True)
    n = np.bincount(group)
    scores = np.bincount(group, weights=correct)
    # The same seeded prompt draws apply to every model and to paired differences.
    rng = np.random.default_rng(329)
    draws = rng.integers(len(n),size=(5000,len(n)))
    return np.quantile(scores[draws].sum(1)/n[draws].sum(1), [.025,.975]).tolist()


def run(data, output, siglip, qwen, expected_sizes=(12000, 1500, 2000), include_wide=False,
        extra_models=()):
    splits, signature = dataset(data, expected_sizes)
    valid, test = splits["validation"], splits["test"]
    y_val, y_test = [np.array([r["label"] for r in s]) for s in [valid,test]]
    groups = [" / ".join(sorted(str(g) for g in r["generators"])) for r in test]
    report, correct_by_model = {}, {}
    models = [("native",siglip), ("linear",siglip), ("mlp",siglip), ("qwen",qwen)]
    if include_wide:
        models.append(("mlp-wide", siglip))
    models.extend(extra_models)
    for model, folder in models:
        if folder is None:
            continue
        v = load_logits(folder, model, "validation", valid, signature)
        z = load_logits(folder, model, "test", test, signature)
        temp = np.exp(minimize_scalar(lambda t:nll(v/np.exp(t),y_val),bounds=(-6,6),method="bounded").x)
        correct = np.where(z == 0, .5, (z > 0) == y_test)
        correct_by_model[model] = correct
        report[model] = dict(accuracy=correct.mean(), accuracy_ci=bootstrap(test,correct),
              nll=nll(z,y_test), ece=ece(z,y_test), validation_temperature=temp,
              calibrated_nll=nll(z/temp,y_test), calibrated_ece=ece(z/temp,y_test),
              generator_pairs={g:dict(n=groups.count(g),accuracy=correct[np.array(groups)==g].mean()) for g in set(groups)})
    delta = {}
    for left,right in itertools.combinations(correct_by_model,2):
        diff = correct_by_model[right] - correct_by_model[left]
        delta[f"{right} minus {left}"] = dict(accuracy_difference=diff.mean(), ci=bootstrap(test,diff))
    disagreements = []
    if "qwen" in correct_by_model and "mlp" in correct_by_model:
        idx = np.flatnonzero(correct_by_model["qwen"] != correct_by_model["mlp"])
        for i in np.random.default_rng(329).permutation(idx)[:20]:
            disagreements.append(dict(**test[i], qwen_correct=correct_by_model["qwen"][i],
                                      mlp_correct=correct_by_model["mlp"][i]))
    output.write_text(json.dumps(dict(manifest=signature,models=report,paired_differences=delta,
                                      disagreements=disagreements),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--siglip",type=Path,required=True)
    p.add_argument("--qwen",type=Path)
    args = p.parse_args()
    run(args.data,args.output,args.siglip,args.qwen)
