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
    audit = root / 'data-audit.json'
    if audit.exists():
        values = json.loads(audit.read_text())
        result['data_audit'] = dict(status=values.get('status'),
            counts=values['selection']['counts'], unique_images=values['selection']['unique_images'],
            truncation={name: {split: report['truncation_fraction']
                for split, report in tokenizer['splits'].items()}
                for name, tokenizer in values['tokenizers'].items()},
            target_policy=values['target_policy'])
    geometry = root / 'geometry-report.json'
    if geometry.exists():
        values = json.loads(geometry.read_text())
        result['geometry'] = {k: values[k] for k in (
            'rank', 'feature_dimension', 'train_comparisons', 'heldout_comparisons',
            'geometry_anchors', 'teacher_samples', 'anchors_per_prompt', 'anchors_per_source',
            'teacher_samples_capacity', 'teacher_count_histogram', 'original_anchor_count_histogram',
            'anchor_weighting', 'original_anchor_cache_bytes',
            'teacher_image_policy', 'teacher_input_resolution',
            'train_gradients', 'numerical_rank', 'trace_H', 'retained_energy',
            'heldout_retained_energy', 'rank_comparison',
            'source_reward_separation',
            'train_pickscore_preference_accuracy', 'heldout_pickscore_preference_accuracy',
        ) if k in values}
    config = root / 'train-config.json'
    if not config.exists():
        config = root / 'resolved-config.json'
    if config.exists():
        values = json.loads(config.read_text())
        result['settings'] = {k: values[k] for k in (
            'learning_rate', 'preservation_weight', 'student_batch', 'teacher_batch',
            'accumulation_steps', 'prompt_sampling', 'updates', 'checkpoint_every',
            'precision', 'strict_numerics', 'student_resolution', 'student_steps', 'gradient_steps',
            'variable_teacher_samples', 'min_teacher_samples', 'geometry_anchor_total', 'ot_sample_policy',
            'teacher_image_policy',
        ) if k in values}
        result['settings']['teacher_image_policy'] = values.get('teacher_image_policy', 'native')
        result['settings']['teacher_input_resolution'] = (
            values.get('student_resolution') if values.get('teacher_image_policy') == 'student_resolution' else None)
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
