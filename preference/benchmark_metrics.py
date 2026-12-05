"""Published benchmark metrics; Pick-a-Pic's tie threshold uses validation only."""
import json
from pathlib import Path

import numpy as np
import torch


def key(prompt, path):
    return json.dumps([prompt, path], ensure_ascii=False)


def pick_value(scores, label, threshold):
    p = torch.softmax(torch.tensor(scores, dtype=torch.float32), dim=0).tolist()
    pred = .5 if abs(p[0] - p[1]) <= threshold else float(p[0] > p[1])
    return 1. if label == pred else (.5 if label == .5 or pred == .5 else 0.)


def rank_value(scores, ranks, dataset):
    scores, ranks = np.asarray(scores), np.asarray(ranks)
    i, j = np.triu_indices(len(scores), 1)
    if dataset == 'imagereward':
        keep = ranks[i] != ranks[j]
        correct = (scores[i] - scores[j]) * (ranks[i] - ranks[j]) < 0
        return int(correct[keep].sum()), int(keep.sum())
    order = torch.argsort(-torch.tensor(scores, dtype=torch.float32)).numpy()
    predicted = np.empty(len(scores), dtype=int)
    predicted[order] = np.arange(len(scores))
    discordant = (predicted[i] - predicted[j]) * (ranks[i] - ranks[j]) < 0
    return int((~discordant).sum()), len(i)


def interval(cases, values):
    _, groups = np.unique([c['model_prompt'].casefold() for c in cases], return_inverse=True)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=values)
    draws = np.random.default_rng(329).integers(len(counts), size=(5000, len(counts)))
    return np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975]).tolist()


def summarize(root, filename='scores.jsonl'):
    root = Path(root)
    cases = json.loads((root / 'cases.json').read_text())
    records = [json.loads(s) for s in (root / filename).read_text().splitlines()]
    scores = {r['key']: r for r in records}
    assert len(scores) == len(records), 'Duplicate score keys'
    report = dict(models={}, paired_improvement={}, overlap=json.loads((root / 'overlap-audit.json').read_text()))
    values_by_model = {}
    for model in ('attention', 'native'):
        def get(case):
            return [scores[key(case['model_prompt'], path)][model] for path in case['images']]
        val = [c for c in cases if c['dataset'] == 'pickapic' and c['split'] == 'validation']
        thresholds = [i / 10 for i in range(11)]
        validation_scores = [np.mean([pick_value(get(c), c['label_0'], t) for c in val]) for t in thresholds]
        threshold = thresholds[int(np.argmax(validation_scores))]
        clean_val = [c for c in val if not c['overlap']]
        assert clean_val
        clean_val_scores = [np.mean([pick_value(get(c), c['label_0'], t) for c in clean_val]) for t in thresholds]
        clean_threshold = thresholds[int(np.argmax(clean_val_scores))]
        model_report = dict(pickapic_calibration=dict(threshold=threshold, candidate_thresholds=thresholds,
                            validation_accuracy=validation_scores, selection='First maximum, official 0.0:0.1:1.0 grid',
                            clean_validation_cases=len(clean_val), clean_threshold=clean_threshold,
                            clean_validation_accuracy=clean_val_scores))
        values_by_model[model] = {}
        for name in ('pickapic', 'imagereward', 'hpdv2'):
            test = [c for c in cases if c['dataset'] == name and c['split'] == 'test']
            if name == 'pickapic':
                values = [pick_value(get(c), c['label_0'], threshold) for c in test]
                counts = [(v, 1) for v in values]
            else:
                counts = [rank_value(get(c), c['ranking'], name) for c in test]
                values = [n / d for n, d in counts]
            values_by_model[model][name] = values
            clean = [i for i, c in enumerate(test) if not c['overlap']]
            result = dict(accuracy=float(np.mean(values)), accuracy_ci95=interval(test, values),
                          prompt_groups=len(test), image_presentations=sum(len(c['images']) for c in test),
                          comparisons=int(sum(d for _, d in counts)),
                          micro_pair_accuracy=float(sum(n for n, _ in counts) / sum(d for _, d in counts)),
                          overlapping_groups=len(test) - len(clean),
                          disjoint_from_training_and_selection_groups=len(clean),
                          disjoint_subset_accuracy=float(np.mean([values[i] for i in clean])) if clean else None)
            if name == 'pickapic':
                non_ties = [c for c in test if c['label_0'] != .5]
                clean_cases = [test[i] for i in clean]
                clean_values = [pick_value(get(c), c['label_0'], clean_threshold) for c in clean_cases]
                result.update(tie_labels=len(test) - len(non_ties),
                              strict_non_tie_accuracy=float(np.mean([(get(c)[0] > get(c)[1]) == c['label_0'] for c in non_ties])),
                              clean_protocol_accuracy=float(np.mean(clean_values)),
                              clean_protocol_ci95=interval(clean_cases, clean_values),
                              clean_protocol_threshold=clean_threshold,
                              full_test_is_heldout=not any(c['overlap'] for c in test))
            if name == 'hpdv2':
                result['raw_annotator_mean_accuracy'] = float(np.mean([
                    np.mean([rank_value(get(c), ranking, name)[0] / rank_value(get(c), ranking, name)[1]
                             for ranking in c['raw_rankings']]) for c in test]))
            model_report[name] = result
        report['models'][model] = model_report
    for name in ('pickapic', 'imagereward', 'hpdv2'):
        test = [c for c in cases if c['dataset'] == name and c['split'] == 'test']
        diff = np.asarray(values_by_model['attention'][name]) - np.asarray(values_by_model['native'][name])
        report['paired_improvement'][name] = dict(accuracy_difference=float(diff.mean()), ci95=interval(test, diff))
    report['protocols'] = {
        'pickapic': '500 test_unique pairs; official tie-aware accuracy; threshold from 500 validation_unique pairs only',
        'imagereward': '466 official test groups / 6399 non-tied comparisons; per-prompt accuracy as in HPSv2 evaluation and ImageReward paper; pooled-pair accuracy also reported',
        'hpdv2': '400 official test groups; mean inversion agreement with released rank field as in official HPSv2 evaluation; raw annotator agreement separately reported',
        'uncertainty': '95% percentile bootstrap intervals, resampling prompt clusters; fixed checkpoint and fixed selected tie threshold',
        'published_baselines': 'Reference table values are published results, not rerun here',
        'limitations': 'Exact prompt, UID and decoded-pixel overlap audited against our training and checkpoint-selection splits; this cannot audit frozen backbone pretraining overlap',
    }
    (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
