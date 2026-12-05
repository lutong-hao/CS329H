"""Inspect saved training logs on CPU; never load models or checkpoints."""
import argparse
import json
import math
from pathlib import Path
import statistics


METRICS = ('loss', 'transport', 'preservation', 'weighted_preservation', 'pickscore_gain', 'grad_norm')


def reject_constant(value):
    raise ValueError(f'non-finite JSON value {value}')


def number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def read_json(path):
    return json.loads(path.read_text(), parse_constant=reject_constant)


def read_rows(path):
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=reject_constant)
            if not isinstance(row, dict):
                raise ValueError('expected a JSON object')
        except (ValueError, TypeError) as error:
            raise ValueError(f'{path}:{line_number}: {error}') from error
        rows.append(row)
    return rows


def training_rows(path):
    rows = read_rows(path)
    if not rows:
        raise ValueError(f'{path}: training log is empty')
    previous = 0
    for index, row in enumerate(rows, 1):
        step = row.get('step')
        if type(step) is not int or step <= previous:
            raise ValueError(f'{path}: row {index}: step must be a positive, strictly increasing integer')
        previous = step
        for field in ('loss', 'transport', 'preservation', 'grad_norm'):
            if not number(row.get(field)):
                raise ValueError(f'{path}: step {step}: {field} must be a finite number')
        for field, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f'{path}: step {step}: {field} is non-finite')
        for field in ('pickscore_gain', 'projected_drift_squared'):
            if field in row and not number(row[field]):
                raise ValueError(f'{path}: step {step}: {field} must be a finite number when present')
        if 'prompt_ids' in row and (not isinstance(row['prompt_ids'], list)
                or any(type(value) is not int or value < 0 for value in row['prompt_ids'])):
            raise ValueError(f'{path}: step {step}: prompt_ids must be a list of nonnegative integers')
    return rows


def optional_object(path, limitations):
    if not path.exists():
        limitations.append(f'{path.name} missing; its diagnostics are unavailable.')
        return {}
    try:
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError('expected a JSON object')
        return value
    except (OSError, ValueError) as error:
        limitations.append(f'{path.name} could not be read: {error}')
        return {}


def mean(values):
    observed = [value for value in values if value is not None]
    return statistics.fmean(observed) if observed else None


def describe_window(rows, series, start, end):
    return dict(first_step=rows[start]['step'], last_step=rows[end - 1]['step'], updates=end - start,
                means={name: mean(series[name][start:end]) for name in METRICS},
                observations={name: sum(value is not None for value in series[name][start:end]) for name in METRICS})


def diagnose(root, window):
    rows = training_rows(root / 'train.jsonl')
    limitations = [
        'Only the total pre-clipping gradient norm is logged; per-term gradient norms and gradient balance cannot be recovered.',
        'Raw and rolling training curves use different sampled prompts/noise; window differences are not paired evidence or held-out quality estimates.',
        'Scalar loss magnitudes and their ratio do not establish the relative gradient contributions of transport and preservation.',
    ]
    config_name = 'train-config.json'
    config = optional_object(root / config_name, limitations)
    if not config:
        config_name = 'resolved-config.json'
        config = optional_object(root / config_name, limitations)
    geometry = optional_object(root / 'geometry-report.json', limitations)
    evaluation = optional_object(root / 'evaluation-report.json', limitations)
    weight, threshold = config.get('preservation_weight'), config.get('max_grad_norm')
    if not number(weight) or weight < 0:
        weight = None
        limitations.append('preservation_weight unavailable; weighted preservation is not inferred.')
    if not number(threshold) or threshold <= 0:
        threshold = None
        limitations.append('max_grad_norm unavailable; clipping frequency cannot be computed.')
    series = {name: [row.get(name) for row in rows] for name in METRICS}
    series['weighted_preservation'] = [row['preservation'] * weight if weight is not None else None for row in rows]
    for name in ('pickscore_gain', 'projected_drift_squared', 'prompt_ids'):
        missing = sum(name not in row for row in rows)
        if missing:
            limitations.append(f'{name} missing in {missing} updates; only observed values are reported.')
    population = geometry.get('train_comparisons')
    if type(population) is not int or population < 1:
        population = None
        limitations.append('Training prompt population unavailable; coverage and expected unique count are unavailable.')
    observed, unique, cumulative = [], set(), []
    known_prompt_rows = sum('prompt_ids' in row for row in rows)
    for row in rows:
        observed.extend(row.get('prompt_ids', []))
        unique.update(row.get('prompt_ids', []))
        cumulative.append(len(unique) if 'prompt_ids' in row else None)
    if 0 < known_prompt_rows < len(rows):
        limitations.append('Prompt history is partial; reported unique prompts and coverage are lower bounds from observed IDs. Sampling-policy expectations may be unavailable.')
    valid_population = population is not None and all(prompt < population for prompt in unique)
    if population is not None and not valid_population:
        limitations.append('Observed prompt IDs exceed the geometry population; actual coverage is unavailable.')
    # A saved policy governs the expected coverage. Missing policy fields in
    # historical configs mean the old replacement sampler; a missing config
    # altogether cannot establish which sampler was used.
    policy = config.get('prompt_sampling', 'with_replacement') if config else None
    policy_source = ('configuration' if 'prompt_sampling' in config else
                     'legacy_default' if config else 'unavailable')
    accumulation = config.get('accumulation_steps')
    valid_accumulation = type(accumulation) is int and accumulation >= 1
    counts_match = (all('prompt_ids' in row and len(row['prompt_ids']) == accumulation for row in rows)
                    if valid_accumulation else None)
    contiguous_from_step_one = all(row['step'] == index for index, row in enumerate(rows, 1))
    complete_prefix = bool(policy in ('with_replacement', 'shuffled_epochs')
                           and contiguous_from_step_one and counts_match and valid_population)
    expected_uniform, expected_shuffled = None, None
    coverage_matches = None
    if policy == 'with_replacement':
        expected_uniform = (population * -math.expm1(len(observed) * math.log1p(-1 / population))
                           if valid_population and population > 1 and known_prompt_rows else
                           (float(bool(observed)) if valid_population and population == 1 and known_prompt_rows else None))
        expectation = ('N * (1 - (1 - 1/N)^draws), assuming independent uniform draws with replacement; '
                       'uses observed draws only and is an expectation, not the actual coverage.')
    elif policy == 'shuffled_epochs':
        if complete_prefix:
            expected_shuffled = min(len(observed), population)
            coverage_matches = len(unique) == expected_shuffled
            expectation = ('min(observed draws, population) for a complete contiguous prefix beginning at step 1 '
                           'with the configured number of prompt draws in every update. This is deterministic '
                           'under shuffled epochs; compare it with actual observed unique IDs.')
            if not coverage_matches:
                limitations.append('Observed unique-prompt coverage contradicts the configured shuffled-epoch prefix; inspect the sampler and log provenance.')
        else:
            expectation = ('Shuffled-epoch expected coverage is unavailable: it requires a contiguous log beginning '
                           'at step 1, complete prompt IDs, a known valid population, and exactly accumulation_steps '
                           'draws per update. No with-replacement expectation is substituted.')
            limitations.append('The observed log does not establish a complete shuffled-epoch prefix; deterministic expected coverage is unavailable.')
    else:
        expectation = 'Sampling policy is unavailable or unsupported; no expected unique-prompt coverage is inferred.'
        limitations.append(f'Prompt sampling policy is unavailable or unsupported ({policy!r}); expected coverage is unavailable.')
    prompt_sampling = dict(
        policy=policy, policy_source=policy_source,
        updates_with_prompt_ids=known_prompt_rows, total_updates=len(rows), population=population,
        complete_prompt_history=known_prompt_rows == len(rows),
        contiguous_from_step_one=contiguous_from_step_one,
        configured_accumulation_steps=accumulation if valid_accumulation else None,
        draw_counts_match_accumulation=counts_match, complete_policy_prefix=complete_prefix,
        actual_draws=len(observed) if known_prompt_rows else None,
        actual_unique=len(unique) if known_prompt_rows else None,
        actual_coverage_fraction=len(unique) / population if valid_population and known_prompt_rows else None,
        expected_unique_under_uniform_sampling=expected_uniform,
        expected_unique_under_shuffled_epochs=expected_shuffled,
        expected_unique_under_configured_policy=(expected_uniform if policy == 'with_replacement' else expected_shuffled),
        coverage_matches_shuffled_prefix_expectation=coverage_matches,
        expectation=expectation,
    )
    retries_path = root / 'amp-retries.jsonl'
    retry_summary = dict(events=None, distinct_step_labels=None,
                         interpretation='Retry events may include old attempts and are not successful optimizer updates.')
    if retries_path.exists():
        try:
            retries = read_rows(retries_path)
            labels = sorted({row['step'] for row in retries if type(row.get('step')) is int})
            retry_summary.update(events=len(retries), distinct_step_labels=labels,
                                 events_without_step=sum(type(row.get('step')) is not int for row in retries))
        except (OSError, ValueError) as error:
            limitations.append(f'amp-retries.jsonl could not be read: {error}')
    else:
        limitations.append('amp-retries.jsonl missing; absence does not prove there were no numerical retries.')
    exceed = sum(value > threshold for value in series['grad_norm']) if threshold is not None else None
    transport_mean = mean(series['transport'])
    weighted_mean = mean(series['weighted_preservation'])
    rank, dimension = geometry.get('rank', config.get('rank')), geometry.get('feature_dimension')
    valid_dimensions = type(rank) is int and type(dimension) is int and 0 < rank < dimension
    if not valid_dimensions:
        limitations.append('Valid rank and feature dimension unavailable; normalized inside/outside drift is unavailable.')
    series['inside_per_coordinate'] = [row.get('projected_drift_squared') / rank
        if valid_dimensions and row.get('projected_drift_squared') is not None else None for row in rows]
    series['outside_per_coordinate'] = [row['preservation'] / (dimension - rank)
        if valid_dimensions else None for row in rows]
    series['cumulative_unique'] = cumulative
    size = min(window, len(rows))
    if 2 * size > len(rows):
        limitations.append('The first and last windows overlap because the log is shorter than twice the requested window.')
    gaps = rows[-1]['step'] - rows[0]['step'] + 1 - len(rows)
    if gaps:
        limitations.append(f'The logged step range has {gaps} missing labels; counts refer to observed successful rows only.')
    summary = dict(schema_version=1, output=str(root), config_source=config_name if config else None,
        rolling_window_updates=window,
        updates=dict(count=len(rows), first_step=rows[0]['step'], last_step=rows[-1]['step'], missing_step_labels=gaps),
        prompt_sampling=prompt_sampling,
        windows=dict(first=describe_window(rows, series, 0, size), last=describe_window(rows, series, len(rows) - size, len(rows))),
        clipping=dict(max_grad_norm=threshold, observed_updates=len(rows), exceed_count=exceed,
                      exceed_fraction=exceed / len(rows) if exceed is not None else None,
                      norm='Total gradient norm measured before clipping, after AMP unscaling.'),
        scalar_loss_scales=dict(preservation_weight=weight, mean_transport=transport_mean,
            mean_raw_preservation=mean(series['preservation']), mean_weighted_preservation=weighted_mean,
            weighted_preservation_to_transport_ratio=weighted_mean / transport_mean
                if weighted_mean is not None and transport_mean != 0 else None),
        drift_normalization=dict(rank=rank if valid_dimensions else None, feature_dimension=dimension if valid_dimensions else None,
                                 inside='projected_drift_squared / rank', outside='preservation / (feature_dimension - rank)'),
        amp_retries=retry_summary,
        evaluation=dict(available=bool(evaluation), heldout_prompts=evaluation.get('heldout_prompts'),
                        samples_per_prompt=evaluation.get('samples_per_prompt'), metrics=evaluation.get('metrics')),
        limitations=limitations)
    return summary, rows, series


def plot_curves(path, rows, series, summary, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    steps = [row['step'] for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    def draw(ax, values, label, color='tab:blue'):
        if not any(value is not None for value in values):
            return False
        numeric = [float('nan') if value is None else value for value in values]
        rolling = [mean(values[max(0, index - window + 1):index + 1]) for index in range(len(values))]
        rolling = [float('nan') if value is None else value for value in rolling]
        ax.plot(steps, numeric, color=color, alpha=.25, linewidth=1, label=f'{label}: raw')
        ax.plot(steps, rolling, color=color, linewidth=1.8, label=f'{label}: rolling {window}')
        return True

    for ax, name, title, ylabel in (
        (axes[0, 0], 'transport', 'Transport objective', 'Scalar loss'),
        (axes[0, 1], 'weighted_preservation', 'Weighted preservation objective', 'Weight × raw preservation'),
        (axes[0, 2], 'pickscore_gain', 'Training-sample PickScore gain', 'Adapted minus original'),
        (axes[1, 0], 'grad_norm', 'Total gradient norm before clipping', 'Unscaled norm (symlog)'),
    ):
        if not draw(ax, series[name], name.replace('_', ' ')):
            ax.text(.5, .5, 'Unavailable in saved logs/config', transform=ax.transAxes, ha='center')
        ax.set(title=title, ylabel=ylabel)
    axes[0, 2].axhline(0, color='black', linewidth=.8, linestyle=':')
    threshold = summary['clipping']['max_grad_norm']
    if threshold is not None:
        axes[1, 0].axhline(threshold, color='tab:red', linestyle='--', label=f'Clip threshold {threshold:g}')
    axes[1, 0].set_yscale('symlog', linthresh=threshold or 1)
    drift = axes[1, 1]
    available = draw(drift, series['inside_per_coordinate'], 'Inside U', 'tab:blue')
    available = draw(drift, series['outside_per_coordinate'], 'Outside U', 'tab:orange') or available
    if not available:
        drift.text(.5, .5, 'Rank/dimension or drift unavailable', transform=drift.transAxes, ha='center')
    drift.set(title='Drift normalized by coordinate count', ylabel='Mean squared drift / coordinate')
    coverage = axes[1, 2]
    if any(value is not None for value in series['cumulative_unique']):
        coverage.plot(steps, series['cumulative_unique'], label='Actual observed unique prompts')
    else:
        coverage.text(.5, .5, 'prompt_ids unavailable', transform=coverage.transAxes, ha='center')
    coverage.set(title='Cumulative sampled-prompt coverage', ylabel='Unique observed prompt IDs')
    for ax in axes.flat:
        ax.set_xlabel('Successful optimizer update label')
        ax.grid(alpha=.15)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle('Conditional training diagnostics: prompts/noise vary; scalar losses do not measure gradient balance', fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--no-plot', action='store_true', help='Write JSON only; no third-party packages required')
    args = parser.parse_args()
    if args.window < 1:
        parser.error('--window must be positive')
    try:
        root = args.output.resolve()
        summary, rows, series = diagnose(root, args.window)
        destination = root / 'diagnostics'
        destination.mkdir(exist_ok=True)
        if not args.no_plot:
            plot_curves(destination / 'training-curves.png', rows, series, summary, args.window)
        serialized = json.dumps(summary, indent=2, allow_nan=False) + '\n'
        (destination / 'training-diagnostics.json').write_text(serialized)
        print(serialized, end='')
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'Cannot diagnose training: {error}\n')


if __name__ == '__main__':
    main()
