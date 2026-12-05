"""Check saved Gram matrices and summarize image dependence within each prompt."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    summary = {}
    for folder in sorted((args.root / 'anchors-1024').iterdir()):
        if not (folder / 'report.json').exists():
            continue
        report = json.loads((folder / 'report.json').read_text())
        anchors = [json.loads(line) for line in (folder / 'anchors.jsonl').read_text().splitlines()]
        gram = np.load(folder / 'gram.npy')
        assert gram.shape == (len(anchors), len(anchors))
        assert all(a['prompt'] == b['prompt'] for a, b in zip(anchors[::2], anchors[1::2]))
        half = len(anchors) // 2
        assert not ({a['prompt'] for a in anchors[:half]} & {a['prompt'] for a in anchors[half:]})
        assert np.allclose(gram, gram.T, atol=1e-12, rtol=1e-10)
        spectrum = report['spectrum']
        assert np.isclose(np.trace(gram), spectrum['trace'], atol=1e-12, rtol=1e-8)
        assert np.isclose(gram.sum() / len(gram) / np.trace(gram),
                          spectrum['mean_gradient_energy_fraction'], atol=1e-10)
        norm2 = gram.diagonal()
        i = np.arange(0, len(gram), 2)
        pair_cosine = gram[i, i + 1] / np.sqrt(norm2[i] * norm2[i + 1])
        if folder.name == 'pickscore-normalized':
            # The exact score is tau * dot(image, text), so g = tau * text.
            assert np.allclose(pair_cosine, 1, atol=1e-6)
            assert np.allclose(gram[::2], gram[1::2], atol=1e-9, rtol=1e-6)
        summary[folder.name] = {
            'within_prompt_image_gradient_cosine': {
                'mean': float(pair_cosine.mean()),
                'median': float(np.median(pair_cosine)),
                'minimum': float(pair_cosine.min()),
                'maximum': float(pair_cosine.max()),
            },
            'largest_single_anchor_fraction_of_total_gradient_energy': float(norm2.max() / norm2.sum()),
            'mean_gradient_energy_fraction': spectrum['mean_gradient_energy_fraction'],
            'prefix_k90': {n: s['dimensions']['0.9'] for n, s in report['sample_size_checks'].items()},
            'cross_anchor_subspace_check': report['cross_anchor_subspace_check'],
            'checks': 'Gram symmetry, trace, mean-gradient energy, prompt pairing and disjoint halves passed',
        }
    assert len(summary) == 4, 'Expected ImageReward and all three PickScore feature boundaries'
    (args.root / 'geometry-diagnostics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
