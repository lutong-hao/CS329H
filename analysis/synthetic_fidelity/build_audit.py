"""Build the audit text from verified metrics; formulas describe the actual implementation."""
from pathlib import Path
import json
import os
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('SYNTHETIC_FIDELITY_OUTPUT', str(REPO/'output/synthetic-fidelity-20261205')))
ROOT.mkdir(parents=True, exist_ok=True)
s=json.loads((ROOT/'oracle_summary.json').read_text());g=json.loads((ROOT/'archived_gate_audit.json').read_text())
assert s['status']=='verified'
rows=[]
for M,r in [(3,8),(8,8),(16,8),(32,8),(3,2),(3,4),(3,16)]:
 x=next(x for x in g['summary'] if x['world']==f'styles{M}_rank{r}')
 q=x['teacher']['style_distance_ratio'];t=x['student']['style_tv']
 rows.append(f"{M} & {r} & {x['teacher_pass']}/4 & {x['student_pass']}/4 & {x['joint_pass']}/4 & {q['min']:.2f}--{q['max']:.2f} & {t['min']:.3f}--{t['max']:.3f} "+r'\\')
newtable=[]
for x in s['matched']:
 m=int(x['world'].split('_')[0][6:]);label='Learned' if x['teacher_source']=='learned_teacher' else 'Exact'
 gain=x['gain_pp'];newtable.append(f"{m} & {label} & {x['preference_reward']['mean']:.3f} & {x['isotropic_reward']['mean']:.3f} & {x['mean_preservation_raw']:.5f} & {gain['mean']:+.2f} & {gain['positive_seeds']}/4 "+r'\\')
audits=[json.loads(p.read_text()) for p in sorted((ROOT/'remote').glob('styles*/seed*/oracle-audit.json'))]
assert len(audits)==8
assert all(x['exact_target_by_construction'] for x in audits)
checks=[json.loads(p.read_text()) for p in sorted((ROOT/'remote').glob('styles*/seed*/preflight.json'))]
max_replay=max(v for x in checks for y in x['replay'] for v in y['absolute_differences'].values())
new=[x for x in s['matched'] if x['teacher_source']=='exact_target']
conclusion='The preference-OT advantage persists with an exact teacher in both tested settings.' if all(x['gain_pp']['positive_seeds']==4 for x in new) else 'The exact-teacher comparison changes the evidence; the paired results below show where the advantage persists.'
text=r'''\documentclass[10pt]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,booktabs,graphicx,enumitem}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\newcommand{\D}{D_\perp}
\begin{document}
\begin{center}\Large\textbf{Synthetic generator fidelity audit}\\[3pt]\normalsize Archived diagnostics and a paired exact-teacher control\end{center}
\textbf{Finding.} '''+conclusion+r''' This addresses teacher approximation error while holding the original student, reward model and learned geometry fixed. It does not establish fidelity of the original baseline teacher.

\textbf{What the archived gates test.}
For generator $q$, let $\widehat\pi_q$ be nearest-style assignment frequencies,
$v_q=\operatorname{mean}_{c,j}\widehat{\operatorname{Var}}[(U_\star^\top X_q)_j\mid c]$, and
\[
 d_q=\mathbb E_{c,X_q}\min_m\|V_\star^\top(X_q-s_m)\|^2.
\]
Independent draws from the specified target give $v_q^\star,d_q^\star$.
The three gates are
$\frac12\|\widehat\pi_q-\pi_q\|_1\le0.15$,
$0.5\le v_q/v_q^\star\le1.5$, and $d_q/d_q^\star\le2$.
A setting passes jointly only if both generators pass and the teacher has higher mean oracle reward than the student on the validation contexts.
The archived code records these diagnostics without dropping seeds.

\begin{center}\small
\begin{tabular}{rrrrrrr}\toprule
Styles & Rank & Teacher & Student & Joint & Teacher $d/d^\star$ & Student style TV\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{center}
Counts are passing seeds out of four; ranges span all four seeds. The baseline teacher fails only the style-distance gate (2.068--2.095 versus the threshold 2). Rank-16 teachers fail the same gate. The 32-style students trigger style-frequency TV, but that flag is confounded as explained below. All 8-/16-style generators pass. The complete per-seed gate components and raw reference statistics are in \texttt{gate\_components.csv}.

\textbf{A false-positive mechanism in the 32-style gate.}
Noisy neighboring styles overlap. Nearest-prototype assignment frequencies therefore differ from the latent mixture weights even under the exact target. Its archived student-target samples have TV 0.179--0.187, exceeding 0.15 in all four seeds. Generated-versus-exact assignment TV is only 0.043--0.080. The historical counts above are unchanged, but this frequency flag alone is not evidence of generator mismatch. A corrected check should compare observable assignments with the target's observable assignments, or with its noise-induced confusion probabilities.

\textbf{Why a pass is not full fidelity.}
These checks cover style frequencies, average content variance and distance to styles. They do not test the full conditional content distribution. Even the passing teachers have substantially larger content-catalog error than exact target draws. Therefore we also replace the learned teacher with independent samples from the known mixture distribution, instead of treating a gate pass as proof of fidelity.

\textbf{Paired intervention.}
For the baseline and the passing 8-style setting, the teacher bank is sampled as
$X_T=v_J+s_S+\epsilon$, with
$\Pr(J=j\mid c)\propto\exp(\kappa_Tc^\top A v_j)$,
$S\sim\pi_T$, and $\epsilon\sim\mathcal N(0,\sigma_x^2I_d)$.
Training, validation and test teacher banks use separate seeded draws.
The starting student, learned reward, geometry, contexts, bank sizes, optimizer and penalty grid are held fixed within seed; each adapted model starts afresh from that student. The sampler uses the specified target distribution; the adaptation loss receives samples, not the oracle matrix.

The VM ran 304 new endpoints: two settings, four seeds, two OT methods and 19 penalties, each with 400 updates. Before this intervention, 16 archived control endpoints were replayed. Their largest absolute discrepancy in reward, normalized preservation or gap closure was '''+f'{max_replay:.2g}'+r'''. All saved new test outputs were reloaded to recompute these metrics, and fixed-input hashes were checked. All model fitting ran remotely.

\newpage
\textbf{Results on common axes.}
Changing the teacher changes the usual normalization denominators. To avoid this confound, both sources use the original learned teacher $L$ as the reference:
\[
 E^{(L)}_\perp=\frac{\D(P_\theta,P_0)}{\D(P_L,P_0)},\qquad
 G^{(L)}=\frac{\bar r_\theta-\bar r_0}{\bar r_L-\bar r_0}.
\]
At $E^{(L)}_\perp=0.10$, the table gives raw reward, raw preservation, and the paired difference in reference-gap units. Values are interpolated separately within each seed's measured support, then averaged; no endpoint is extrapolated. This is a descriptive test-curve comparison, not a selected deployment policy or a trained interpolated model.

\begin{center}\small\setlength{\tabcolsep}{5pt}
\begin{tabular}{rlrrrrr}\toprule
Styles & Teacher & Ours: $\bar r$ & Iso.: $\bar r$ & Raw $\D$ & Gain (pp) & Positive seeds\\\midrule
'''+ '\n'.join(newtable)+r'''
\bottomrule\end{tabular}\end{center}
'''+f"The exact-teacher checks pass jointly in {sum(x['passed'] for x in audits)}/8 world--seed cases. "+r'''The exact sampler follows the intended teacher population by construction; the initial student remains the archived approximation.

\begin{center}\includegraphics[width=\linewidth]{oracle_raw_tradeoff.pdf}\end{center}
\small Curves use raw metrics and four-seed means at each penalty; solid/dashed lines distinguish learned/exact teacher samples. The dotted line is the mean raw preservation corresponding to the table's per-seed common target. The zoomed display shows measured curve segments; all 608 old/new endpoints are retained in \texttt{paired\_raw\_endpoints.csv}.\normalsize

\begin{center}\includegraphics[width=0.83\linewidth]{oracle_paired_gain.pdf}\end{center}
\small Paired preference-minus-isotropic differences at the common target. Dots are means of the exactly enumerated four-seed bootstrap; bars are symmetric mean $\pm1.96$ bootstrap standard deviations. With only four seeds, these normal-approximation intervals are exploratory, not strong population guarantees.\normalsize

\textbf{Scope.}
The geometry stays frozen to isolate teacher samples; this does not test refitting the geometry on the exact teacher. The study uses one finite teacher bank per world and seed and the existing optimization grid. The summary also retains checks using the exact-teacher normalization and nondominated curves. Historical DPO results use 8,000 updates versus OT's 400 and different hyperparameter sweeps; they are not compute matched. DPO does not train against the teacher bank, so this intervention does not entail a new DPO training run.
\end{document}
'''
(ROOT/'fidelity_audit.tex').write_text(text)
print(conclusion)
