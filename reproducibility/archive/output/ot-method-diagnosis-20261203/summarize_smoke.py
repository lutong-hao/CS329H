from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
rows=[json.loads(l) for l in (OUT/'smoke-feature-records.jsonl').read_text().splitlines()]
summary=json.loads((OUT/'smoke-feature-summary.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(14,4.2))
colors={'metric':'#2563eb','euclidean':'#d97706','subspace':'#64748b'}
labels={'metric':'Learned Hc metric','euclidean':'Full Euclidean','subspace':'Unweighted U'}
for p in range(2):
 ax=axes[p]
 for kind in colors:
  a=next(r for r in rows if r['test']=='feature_descent' and r['prompt_id']==p and r['kind']==kind)
  ax.plot([x['step'] for x in a['trace']],[x['score']-a['base_score'] for x in a['trace']],label=labels[kind],color=colors[kind],lw=2)
 ax.axhline(a['teacher_score']-a['base_score'],ls='--',color='#111827',lw=1,label='Teacher mean gain')
 ax.set_title(['Apples (small teacher gap)','Fox (large teacher gap)'][p]);ax.set_xlabel('Feature optimizer steps');ax.set_ylabel('Mean PickScore gain')
 ax.grid(alpha=.15)
ax=axes[2]
for i,kind in enumerate(colors):
 vals=[next(r for r in rows if r['test']=='local_alignment_and_fd' and r['prompt_id']==p and r['kind']==kind and r['epsilon']==.05 and r['scaling']==.8)['descent_reward_cosine'] for p in range(2)]
 ax.bar([p+(i-1)*.23 for p in range(2)],vals,width=.22,color=colors[kind],label=labels[kind])
ax.set_xticks([0,1],['Apples','Fox']);ax.set_ylabel('Cosine with reward ascent');ax.set_title('Initial local alignment');ax.set_ylim(0,1.05);ax.grid(axis='y',alpha=.15)
axes[0].legend(fontsize=8,loc='lower right')
fig.suptitle('Real cached SDXL/SD1.5 features: OT has a useful feature-space direction',fontsize=14)
fig.text(.5,.01,'Two-prompt rank-4 smoke bank only. Unconstrained pooled features; these are not LoRA updates or generated-image gains.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.05,1,.95]);fig.savefig(OUT/'smoke-feature-oracle.png',dpi=180)
lines=['OT feature-space diagnostic on real cached smoke features','',
'Scope: two original smoke prompts, two SDXL teacher and two original SD1.5 student features each, pooled PickScore dimension 1280, global subspace rank 4. This is not the public1k bank or the step-250 adapters. No GPU, sampling, or model-weight changes occurred.',
'', 'Exact-head reconstruction:',
'Using the cached visual projection W, saved scalar score r and feature gradient g, recover scaled normalized text v = ||Wf|| (WW^T)^(-1) Wg + r normalize(Wf). The nonlinear score is v^T normalize(Wf). Four independent reconstructions per prompt agree to relative 5.53e-6. Saved-score maximum error = 2.50e-6; saved-gradient relative error <= 2.08e-7. This validates using the locally cached projection for these features.',
'', 'Local direction and practical feature steps:']
for p in range(2):
 m=next(r for r in rows if r['test']=='geometry_mechanism' and r['prompt_id']==p)
 lines.append(f'Prompt {p}: Hc top eigenvalue fraction={m["top_local_trace_fraction"]:.6f}, effective rank={m["effective_rank"]:.6f}.')
 for kind in colors:
  z=next(r for r in rows if r['test']=='local_alignment_and_fd' and r['prompt_id']==p and r['kind']==kind and r['epsilon']==.05 and r['scaling']==.8)
  d=next(r for r in rows if r['test']=='feature_descent' and r['prompt_id']==p and r['kind']==kind)
  gains=m['finite_steps'][kind]['score_gains_at_feature_norm_025']
  lines.append(f'  {kind}: reward-ascent cosine={z["descent_reward_cosine"]:.6f}; actual mean score gain at total feature displacement norm 0.25={sum(gains)/len(gains):.6f}; 80-step mean score {d["base_score"]:.6f} -> {d["trace"][-1]["score"]:.6f}, teacher mean={d["teacher_score"]:.6f}.')
lines += ['', 'Interpretation:',
'The learned metric is strongly reward-aligned on both real smoke prompts and substantially more reward-efficient locally than dimension-normalized Euclidean or unweighted-subspace OT. Low effective local rank alone is therefore not evidence of failure. Reward gradients for one text query are nearly collinear because the score is a normalized linear projected-feature readout.',
'The 80-step feature optimizer uses normalized direction with a maximum norm 0.25 per step, backtracks only the relevant OT objective, and never reward-selects the update. All methods receive the same maximum path-length opportunity but their actual displacements and backtracking counts differ; this is an objective-direction diagnostic, not an optimized hyperparameter comparison.',
'Projected teacher targets x0 + (y-x0)UU^T reach numerically zero learned OT and zero preservation at scores 20.179754 and 21.454009, compared with originals 19.809366 and 17.240102. Thus simultaneously improving feature reward and satisfying preservation is feasible here. Such feature vectors may not be reachable by any image or shared LoRA; this experiment does not test attainability.',
'At feature level the OT gradient lies in span(U), while preservation lies in its orthogonal complement. Their measured cosine is 0 and -1.70e-17; OT complement fraction <=3.18e-9. A conflict in LoRA parameter space can still occur after the sampler Jacobian mixes those directions. Turning preservation down alone cannot diagnose that coupling.',
'', 'Sinkhorn derivative check:',
'CPU float64 central differences along normalized negative OT gradient at eps=0.05, step=1e-4: worst relative derivative error across the two prompts and three metrics is 2.15e-4 at production scaling 0.8, and <=1.92e-8 at scaling 0.95 or 0.99. The 2x2 bank offers no evidence of a material solver-gradient error, but it does not validate convergence for larger public-bank supports.',
'', 'What follows:',
'Prioritize measuring shared-LoRA replay of the favorable feature-space step: freeze an OT plan or barycentric feature target, fit it with a controlled shorter-horizon or supervised denoising update, and evaluate full-sampler held-out reward. Compare feature target gain against achieved feature displacement and parameter-gradient cancellation. Use exact same initial samples/teacher bank and matched gradient budgets.',
'Test metric shrinkage/isotropic floors or teacher-score weighting only as separate ablations with held-out generated-image evaluation. These data do not justify replacing Hc with Euclidean OT or assuming more anchors will create many independent reward directions.',
'An additional weak-direction stress test and concrete countermeasure are saved in smoke-weak-direction-control.json. At feature displacement norm 5 per image along the weakest Hc direction, the original global preservation is zero and metric movement cost is only 3.73e-6 / 7.75e-7, yet the nonlinear score falls about 0.07-0.08. At norm 20 the score falls about 1 point. These deliberately off-manifold perturbations establish a finite-distance blind spot of the local metric; they are not measured LoRA drift.',
'With the same 80-step feature optimizer and preservation weight 0.01, preserving the complement of the leading prompt-local direction (instead of the global rank4 subspace) gives final scores 20.206911 / 21.897325, compared with original preservation 20.206436 / 21.641299. Fox weak-local displacement norm falls 4.60 -> 1.57. Full-feature proximal preservation yields 20.197554 / 21.767668. This is preliminary support for a local weak-direction preservation ablation, not a validated training fix; objectives differ and only two prompts were tested.',
'The original apples transport run raises the mean by 0.397 but lowers one individual image by 0.233 while raising the other by 1.027. Distribution matching does not promise per-image preference improvement, especially when all teacher targets receive equal weight regardless of score.',
'For definitive claims about the original 1000-prompt run, obtain its geometry/anchor tensor archive; local receipts report its existence but the archive was not available here. The present scope remains deliberately limited.',
'', 'Files:',
'smoke_feature_oracle.py: reproduces all computations, input hashes and protocol in summary.',
'smoke-feature-records.jsonl: raw 68 records, all epsilon/scaling/FD sweeps, trajectories, geometry mechanisms.',
'smoke-feature-summary.json: validated reconstruction, provenance, exact original protocol.',
'smoke-feature-oracle.png: feature trajectories and local alignment.',
]
(OUT/'smoke-feature-findings.txt').write_text('\n'.join(lines)+'\n')
print(str(OUT/'smoke-feature-findings.txt'))
