"""Audit prompt exposure, preference signal, and comparison support from logs."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'review-training-20261203-v2/results/public1k-debug-2026-12-03'


def read(path):
    with gzip.open(path, 'rt') if path.suffix == '.gz' else path.open() as f:
        return [json.loads(s) for s in f if s.strip()]


def stats(a):
    a = np.asarray(a, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
        p10=float(np.quantile(a, .1)), p90=float(np.quantile(a, .9)))


def main():
    train_path = next(ROOT.glob('*dpo*/train.jsonl'))
    prefs_path = next(ROOT.glob('*dpo*/preferences.jsonl.gz'))
    eval_path = next(ROOT.glob('*pres1e-2*/evaluation.jsonl.gz'))
    train, prefs, evaluation = map(read, (train_path, prefs_path, eval_path))
    visits = Counter(i for s in train for i in s['prompt_ids'])
    assert len(train) == 250 and len(visits) == 1000 and set(visits.values()) == {1}
    banks, groups = defaultdict(dict), defaultdict(list)
    for p in prefs:
        assert p['winner'] == int(p['scores'][1] > p['scores'][0])
        groups[p['prompt_id']].append(p)
        for index, score in zip(p['image_indices'], p['scores']):
            assert index not in banks[p['prompt_id']] or banks[p['prompt_id']][index] == score
            banks[p['prompt_id']][index] = score
    margins = [abs(p['margin']) for p in prefs]
    high_low, components = [], []
    for pid, bank in banks.items():
        scores = sorted(bank.values())
        high_low.extend(scores[-1-i] - scores[i] for i in range(len(scores)//2))
        parent = {i:i for i in bank}
        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for p in groups[pid]:
            a,b = p['image_indices']
            parent[find(a)] = find(b)
        components.append(len({find(i) for i in bank}))
    windows=[]
    for start in range(0,250,50):
        rows=train[start:start+50]
        w=np.array([r['winner_mse']-r['reference_winner_mse'] for r in rows])
        l=np.array([r['loser_mse']-r['reference_loser_mse'] for r in rows])
        logits=np.array([r['logit'] for r in rows])
        assert np.max(abs(logits+2500*(w-l)))<5e-5
        windows.append(dict(steps=[start+1,start+50],
            **{k:float(np.mean([r[k] for r in rows])) for k in ('loss','logit','implicit_accuracy')},
            mean_winner_mse_change=float(w.mean()),mean_loser_mse_change=float(l.mean()),
            mean_relative_preference_mse_improvement=float((l-w).mean())))
    support=[]
    for row in evaluation:
        values={0:0.0};labels={}
        for pair in row['local_metric_reward_check']['records']:
            a,b=pair['left'],pair['right']
            labels[a],labels[b]=pair['left_label'],pair['right_label']
            if a==0:
                values[b]=-pair['reward_difference']
        teacher=np.array([values[i] for i in values if labels[i].startswith('teacher-')])
        student=np.array([values[i] for i in values if labels[i].startswith('original-')])
        assert abs((teacher.mean()-student.mean())-(row['teacher_pickscore']-row['original_pickscore']))<1e-5
        support.append(dict(prompt_id=row['prompt_id'],
            teacher_student_pair_win_rate=float((teacher[:,None]>student[None,:]).mean()),
            fraction_teachers_above_best_student=float((teacher>student.max()).mean()),
            teacher_minus_student_mean=float(teacher.mean()-student.mean()),
            worst_teacher_minus_student_mean=float(teacher.min()-student.mean()),
            teacher_within_prompt_std=float(teacher.std())))
    # Exact categorical DPO counterexample. The unchanged loss illustrates
    # unidentified probability mass outside compared outcomes; this does NOT
    # claim the diffusion denoising surrogate is exactly a categorical likelihood.
    reference=np.array([.02,.02,.02,.02,.92])
    quality=np.array([22.,20.,21.,19.,16.])
    mass_demo=[]
    for mass in (.8,.08,.008):
        policy=np.array([.75,.25,.75,.25])*mass/2
        policy=np.r_[policy,1-mass]
        ratios=np.log(policy/reference)
        logits=ratios[[0,2]]-ratios[[1,3]]
        mass_demo.append(dict(teacher_mass=mass,dpo_loss=float(np.logaddexp(0,-logits).mean()),
            mean_reward=float(policy@quality)))
    assert np.ptp([a['dpo_loss'] for a in mass_demo])<1e-12
    result=dict(source_commit='29aee47531d690da3282b6b059d69261be09bd94',
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path,prefs_path,eval_path)},
        exposure=dict(updates=len(train),prompts=len(visits),visits_histogram=dict(Counter(visits.values())),
            pair_presentations=sum(r['pairs_processed'] for r in train),
            note='All logged losses are before the first update on each prompt. They are online new-prompt measurements, not fixed-panel training-fit measurements.'),
        windows=windows, random_pair_margin=stats(margins),
        random_pair_fraction_margin_below_01=float(np.mean(np.array(margins)<.1)),
        hypothetical_high_low_pair_margin=stats(high_low),
        hypothetical_high_low_fraction_margin_below_01=float(np.mean(np.array(high_low)<.1)),
        hypothetical_pairing_note='Descriptive counterfactual on cached training scores. Leaves the median image unpaired for odd banks; not a validated training improvement.',
        pair_graph_components_per_prompt=stats(components),
        teacher_vs_student_heldout={k:stats([r[k] for r in support]) for k in support[0] if k!='prompt_id'},
        teacher_vs_student_note='200 development prompts, all real teachers and four baseline SD1.5 samples per prompt. Prompt-weighted, not a new heldout evaluation.',
        categorical_dpo_counterexample=mass_demo,
        counterexample_note='Exact categorical likelihood DPO with beta=1; conceptual illustration, not a numerical simulation of production diffusion loss.')
    (HERE/'dpo-signal-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2))


if __name__=='__main__':main()
