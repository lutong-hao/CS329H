"""Print the small reports needed to decide the next experiment stage."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    root = parser.parse_args().output
    if not (root / 'status.json').exists():
        parser.error(f'No status.json in {root}; inspect the Slurm log first')
    result = {'output': str(root), 'status': json.loads((root / 'status.json').read_text())}
    geometry = root / 'geometry-report.json'
    if geometry.exists():
        values = json.loads(geometry.read_text())
        result['geometry'] = {k: values[k] for k in (
            'rank', 'feature_dimension', 'train_comparisons', 'heldout_comparisons',
            'train_gradients', 'numerical_rank', 'trace_H', 'retained_energy',
            'heldout_retained_energy', 'rank_comparison',
            'train_pickscore_preference_accuracy', 'heldout_pickscore_preference_accuracy',
        ) if k in values}
    summary = root / 'summary.json'
    if summary.exists():
        values = json.loads(summary.read_text())
        result['training'] = {k: values[k] for k in (
            'optimizer_updates', 'maximum_training_cuda_gib', 'recorded_update_seconds',
            'last_training_update', 'evaluation',
        ) if k in values}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
