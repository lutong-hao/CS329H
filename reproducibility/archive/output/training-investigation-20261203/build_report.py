"""Render the investigation without adding claims beyond the saved analyses."""
import base64,html,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
read=lambda name:json.loads((HERE/name).read_text())
m=read('mds-analysis.json');c=read('mechanisms.json');h=read('head-controls.json');s=read('solver-check.json')
audit=json.loads((HERE.parent/'review-20261203/audit.json').read_text())

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax=axs[0,0]
T=[np.mean([r['original_ot'] for r in m['records']]),np.mean([r['adapted_ot'] for r in m['records']])]
P=[0,.01*np.mean([r['preservation'] for r in m['records']])]
ax.bar(['Original','OT step 250'],T,color='#4279b4',label='Transport')
ax.bar(['Original','OT step 250'],P,bottom=T,color='#d98446',label='0.01 × preservation')
ax.set_ylabel('Held-out combined objective (lower is better)');ax.set_title('Small matching benefit; larger preservation cost');ax.legend(frameon=False)
ax=axs[0,1]
ax.plot(m['line_alphas'],np.array(m['mean_line_combined'])-m['mean_line_combined'][0],marker='o',color='#ad553f')
ax.axhline(0,color='#777',lw=.8);ax.set_xscale('symlog',linthresh=.001)
ax.set_xlim(0,1.05);ax.set_xticks([0,.001,.01,.1,1],labels=['0','0.001','0.01','0.1','1'])
ax.set_xlabel('Fraction of final feature displacement, α');ax.set_ylabel('Combined objective change vs original')
ax.set_title('Feature interpolation — not LoRA interpolation')
ax=axs[1,0]
clips=[1,5,10];full=c['adam']['full_history']['1e-08'];branch=c['adam']['same_saved_clip1_history_next_step_displacement']
ax.plot(clips,[full[str(float(x))]['displacement_l2']/full['1.0']['displacement_l2'] for x in clips],'o-',label='Threshold used for all 250 updates')
ax.plot(clips,[branch[str(float(x))]/branch['1.0'] for x in clips],'s-',label='Threshold changed only after step 200')
ax.set_xticks(clips);ax.set_xlabel('Clipping threshold');ax.set_ylabel('Displacement norm / clip-1 norm')
ax.set_title('CPU Adam control: artificial directions');ax.legend(frameon=False,fontsize=8)
ax=axs[1,1]
counts=[2,4,8,16];ct=c['entropy_and_counts']['teacher_subsampling']
ax.plot(counts,[100*ct[str(x)]['mean_relative_gradient_error']['mean'] for x in counts],marker='o',color='#4279b4')
ax.set_xticks(counts);ax.set_xlabel('Teacher images sampled from the cached bank')
ax.set_ylabel('Mean relative metric-gradient error (%)');ax.set_title('Keep all teachers: cached targets are cheap')
fig.suptitle('PickScore training investigation · December 3, 2026',fontsize=16)
fig.savefig(HERE/'investigation.png',dpi=170)
fig.savefig(HERE/'investigation.pdf')
plt.close(fig)

img=base64.b64encode((HERE/'investigation.png').read_bytes()).decode()
mean_fraction=100*m['mean_only_fraction_original']
cos=m['cosine_ot_vs_mean_gradient']['mean']
content=f'''<!doctype html><html><head><meta charset="utf-8"><title>PickScore training investigation</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;color:#202938;max-width:1050px;margin:40px auto;padding:0 25px}}h1{{line-height:1.15}}p{{margin:1em 0}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:10px;border-bottom:1px solid #d7dce4;text-align:left;vertical-align:top}}th{{background:#eef2f7}}code{{background:#eef2f7;padding:2px 4px}}.scope{{padding:16px;background:#eef4fb;border-left:4px solid #4279b4}}img{{width:100%}}small{{color:#526071}}a{{color:#2765a8}}</style></head><body>
<h1>PickScore training: what went wrong and what to change</h1>
<p>Independent CPU investigation · December 3, 2026 · Training branch <code>lhao/training-artifacts</code>, commit <code>5708a4e</code>.</p>
<p class="scope"><strong>Conclusion:</strong> there is no evidence here of a broken OT solver or insufficient local rank as the main cause. The leading explanation is difficulty converting a useful feature-space matching signal into LoRA updates that improve reward while preserving other features. This is supported by the recorded outcomes, independent feature optimization, and older parameter-gradient probes; it is not a proven diagnosis of the current adapter’s optimizer state. Current checkpoint tensors and component gradients were not published.</p>
<p>All computations ran locally on CPU. No VM or GPU was started, no cloud spend was incurred, and no training branch or production run was modified. A tested, isolated code patch is included.</p>
<img alt="Four quantitative investigation panels" src="data:image/png;base64,{img}">
<p><strong>What was independently computed.</strong> I reconstructed all pairwise OT coordinates for 200 development prompts from their saved quadratic distances. Classical multidimensional scaling recovers the transformed feature coordinates up to rotation/translation, which is sufficient for the OT problem. The worst distance reconstruction error was {m['reconstruction_error']['max']:.2g}, and the worst discrepancy across 400 original/adapted OT values was {m['ot_reproduction_absolute_error']['max']:.2g}. This reconstruction does not recover pixels, original pooled features, or LoRA parameters. I also ran entropy and teacher-subsampling sweeps on 50 preselected prompts, finite-difference solver checks, an Adam algebra control, and feature optimization on a separate set of 23 prompts with cached real-image embeddings.</p>
<table><tr><th>Issue</th><th>Conclusion from the investigation</th><th>What to change</th></tr>
<tr><td>Weak reward gain</td><td>Final gain +0.01245, 95% CI [−0.00116, +0.02581]. Step 10→250 adds only +0.00401, CI [−0.00975, +0.01741]. About 20 logged training hours produced no resolved improvement.</td><td>Stop extending this configuration. Require a small fixed-batch learning control before another long run.</td></tr>
<tr><td>Preservation vs matching</td><td>Outside-U drift rises from 7.72 to 9.99. The held-out objective T+0.01P rises from 0.1014 at initialization to 0.2001 after training.</td><td>Test smaller actual Adam steps first; compare preservation weights at a stable step size. Measure component gradients after pulling them back to LoRA parameters.</td></tr>
<tr><td>Clipping every update</td><td>Every recorded completed-run norm exceeds 10. Changing an always-active threshold rescales all gradients; Adam mostly cancels that constant factor across its entire history.</td><td>Do not treat clip 1→10 as an effective-learning-rate fix. Prioritize learning rate and per-prompt gradient influence. A saved-state clipping switch tests a transient, not an alternative full training policy.</td></tr>
<tr><td>Near-rank-one H_c</td><td>The production median top-eigenvalue fraction is 99.5%. This is consistent with the normalized linear PickScore head, not evidence that 64 anchors were accidentally reduced to one observation.</td><td>Keep current geometry for the first optimization controls. Do not spend on 128 new anchors to force rank. Global/isotropic metric ablations change the objective and should be separate experiments.</td></tr>
<tr><td>Large image banks per update</td><td>{mean_fraction:.2f}% of the original aggregate OT value is the exact mean-position term. Teacher subsampling adds noise but cached teacher targets cost little.</td><td>Keep all 17–32 teachers; decouple fresh student count. Start with eight students per prompt as a pilot, then compare against the full count. More prompts per update is a useful candidate, not yet a measured LoRA improvement.</td></tr>
<tr><td>Missing evaluations</td><td>The same GitHub commit still lacks final DPO evaluation, completed λ=0.005 training, and the real-model clipping diagnostic.</td><td>No inference about their final success is possible. Evaluate available checkpoints before ranking methods. Step-10 comparisons are paired but inconclusive for reward.</td></tr>
</table>
<p><strong>The matching objective is largely a mean-matching objective.</strong> In transformed coordinates q=fU√H_c√(2/k), the translation term is ½‖mean(q_student)−mean(q_teacher)‖². It accounts for {mean_fraction:.2f}% of total baseline OT loss over the 200 prompts. The mean-gradient and OT-gradient cosine averages {cos:.5f}. This is a statement about the observed distributions, not a universal identity for Sinkhorn OT. On 50 prompts, reducing ε from 0.05 to 0.0001 only lowers the mean-term share from 99.43% to 97.50%; entropy alone does not explain the mean dominance. Distribution-shape matching is small compared with the teacher/student mean gap.</p>
<p><strong>The solver is not the leading suspect.</strong> Against a more accurate ε-scaling schedule, the default gradient’s median relative difference is {100*s['gradient_relative_error']['median']:.4f}%, with maximum {100*s['gradient_relative_error']['max']:.3f}%. Its minimum cosine with the reference is {s['gradient_cosine']['min']:.8f}. Directional finite differences on the actual reconstructed problems also agree closely. These tests check the feature loss; they do not validate full-size diffusion backpropagation on CUDA.</p>
<p><strong>Why H_c has one dominant direction.</strong> For r(f,c)=a·tᵀe, e=Wf/‖Wf‖, the gradient is a/‖Wf‖·Wᵀ[t−(tᵀe)e]. Holding the prompt fixed leaves a strong common direction Wᵀt; image-dependent tangent and scale terms produce smaller directions. The measured production spectrum establishes approximate, not exact, rank one. Across prompts those main directions differ, so global H can still need many directions. Bootstrap stability on the separate eight-anchor cached dataset is extremely high even with two draws, but repeated draws are not new images and cannot prove population coverage.</p>
<p><strong>A positive control for the objective.</strong> I fit U64 without the 23 test-comparison prompts, then optimized the four student feature vectors per prompt only inside U64 against four real cached teacher vectors. PickScore improved on all 23 prompts, mean +{h['optimization_reward_gain']['mean']:.3f}, and median OT reduction was {100*h['median_relative_ot_reduction']:.4f}%, with outside-U drift below 10⁻³⁰. This uses 1024-dimensional post-projection embeddings from a separate comparison dataset; production uses 1280-dimensional pooled features. Optimized vectors need not correspond to realizable images. The experiment establishes that local rank one does not inherently prevent useful reward progress; it does not establish LoRA feasibility or image quality.</p>
<p><strong>Preservation and matching cannot conflict at the feature-gradient level.</strong> The matching gradient lies in U, and the preservation gradient lies in U⊥, so their feature-space dot product is zero by construction. The conflict can appear after applying the generator Jacobian transpose: Jᵀg_matching and Jᵀg_preservation need not be orthogonal. Existing proposed feature-gradient cosine logging therefore cannot diagnose parameter-space conflict. Older two-image FP16 probes contain concrete examples of this: one has a parameter-gradient cosine −0.929 and a weighted preservation/matching norm ratio 2.42, so the combined negative gradient actually points uphill on matching. Those are historical probes, not measurements of the new FP32 adapter; Adam’s actual displacement must be checked separately.</p>
<p><strong>The adapter’s final displacement is inefficient.</strong> Along straight lines in feature space from original to adapted samples, the mean matching slope starts negative (−0.00130, 95% CI [−0.00216, −0.00048]), but the preservation cost grows quadratically. Tiny fractions of that movement produce a lower combined objective; the full movement is worse. This motivates smaller-step and component-alignment experiments. It does <em>not</em> imply that scaling LoRA weights by the same fraction reproduces these feature lines, or that a 100× learning-rate reduction is the optimum.</p>
<p><strong>Why raising the clipping threshold is a weak standalone fix.</strong> If every update clips, changing C from 1 to 10 gives g′=10g along an otherwise identical trajectory. Adam’s first moment scales by 10 and its second moment by 100; m/√v stays the same, apart from epsilon and numerical effects. My 250-step CPU control uses the actual observed norm schedule with artificial gradient directions. The displacement difference is ~1.3×10⁻⁶ relatively with epsilon=10⁻⁸, and machine precision with epsilon=0. In contrast, switching the threshold after 200 steps increases the next displacement in this control because the historical moments were not rescaled. Neither synthetic result is a replay of the actual LoRA gradients.</p>
<p><strong>Do not apply the other branch’s normalization preset blindly.</strong> The proposed preset simultaneously removes /64 from the transport cost and divides preservation by 1,216. With weight 1, that corresponds to legacy λ≈1.285×10⁻⁵—about <strong>778× weaker relative preservation</strong> than the current λ=0.01, if entropy is rescaled consistently. Leaving ε=0.05 unchanged also changes the transport coupling: it is equivalent to ε=0.00078125 under the old cost units. A pure cost-unit change requires scaling ε by 64 too, or multiplying the already-computed divergence by 64. I verified consistent cost/entropy rescaling to numerical precision. This preset bundles several causal changes and has not been validated on the current campaign.</p>
<p><strong>Sampling and evaluation.</strong> I would retain the existing 64-anchor geometry and all cached teachers, start a pilot with eight fresh students per prompt, and test 4 versus 8 prompts per update after the fixed-batch control learns. This reduces fresh generation/replay relative to the current average ~30 students per prompt. The benefit in actual LoRA gradient variance is unmeasured; the public evaluation contains only four fresh students per prompt. For evaluation, the current seed-to-seed reward-change variance is large relative to the mean gain. A random-effects estimate suggests 16 matched seeds per prompt could roughly halve the standard error, but this estimate uses only four observed seeds and is uncertain. Use identical prompts/noises across methods, a separate untouched final test set after tuning on these development results, and blinded image review because PickScore supplies both the training signal and the current evaluator.</p>
<p><strong>Concrete code work completed.</strong> The fixed-prompt diagnostic currently demands exactly 32 images per prompt and therefore rejects this valid variable-size bank (406/1,000 training prompts have fewer). The isolated patch validates real per-prompt counts, prevents padded targets from entering diagnostic plans, checks bank counts against the manifest, and supports 8/16 diagnostic students. It adds an opt-in <code>all_teachers</code> training policy, preserving all real targets while using the configured student count, and exposes it through the training-fork CLI. Existing defaults and geometry identities remain intact. Four new cases failed on the original code, then the patched regression runs passed: 85 checks, a further 23 targeted checks after CLI wiring, and six numerical audit checks. The patch applies cleanly to the reviewed commit; it has not been pushed or used for GPU training.</p>
<p><strong>The next controlled run.</strong> Keep FP32, full derivatives through all ten denoising steps, the same geometry, initial LoRA tensors, fixed prompts and noises. First compare four short controls: (1) current selective objective, λ=.01, lr=10⁻⁵; (2) same at lr=3×10⁻⁶; (3) selective matching with λ=0 at lr=3×10⁻⁶; (4) direct PickScore with λ=0 at lr=3×10⁻⁶. Use four fixed training prompts, four student samples and all available teachers, 8 updates each, with component probes and actual parameter-step scales 1, .3 and .1. The existing diagnostic uses one prompt per update in round-robin order; this is an overfit/control experiment, not a production four-prompt update comparison. If smaller steps help, tune lr before λ. If only removing preservation helps, measure parameter-gradient conflict and tune λ. If direct reward learns but OT does not, investigate the metric/subspace. If none learns, inspect the full-size model Jacobian, update direction, gradient replay and sampler before longer runs. Only then move the successful configuration to a short grouped-prompt pilot and complete matched held-out evaluation. These are proposed settings, not GPU-validated winners.</p>
<p><strong>Remaining limits.</strong> No current adapter/optimizer tensors, full feature banks, or generated images were published. A CPU VM would not supply those missing inputs. Consequently I cannot determine the exact current Adam displacement, prove the optimal learning rate or λ, verify split-half stability of the production H on raw gradients, assess actual image style, or manufacture the missing final DPO/λ=.005 results. The new branch references were checked and the training-artifact commit is unchanged.</p>
<p><strong>Files.</strong> <a href="proposed-fixes.patch">Tested patch</a> · <a href="next-run.json">Controlled-run specification</a> · <a href="mds-analysis.json">Reconstructed production metrics</a> · <a href="mechanisms.json">Entropy, sampling and Adam controls</a> · <a href="head-controls.json">Cached-feature optimization</a> · <a href="solver-check.json">Solver derivative checks</a> · <a href="provenance.json">Source/runtime provenance</a> · <a href="reproduce.txt">Reproduction commands</a></p>
<p><small>Sources: <a href="https://github.com/lutong-hao/CS329H/tree/5708a4eb3b0a6b17a9ac2e56e2b719e4eb050be9/results/public1k-debug-2026-12-03">published production evidence</a>; <a href="https://github.com/lutong-hao/CS329H/tree/765ca9ffdf512f430b94293c9680b900b65d14ca/analysis/pickscore_geometry">cached embedding dataset and proposed geometry changes</a>. New calculations are in the linked local scripts and JSON files.</small></p></body></html>'''
(HERE/'report.html').write_text(content)
settings=dict(diagnostic_only=True,run_automatically=False,source_commit='5708a4e',requires='Private prepared model cache, geometry bank and original run files; GPU execution not performed.',
    shared=dict(precision='fp32',strict_numerics=True,gradient_steps=10,prompts=4,student_samples=4,teacher_samples='all actual images',updates=8,evaluate_every=4,gradient_every=4,check_frozen_update=True,update_scales=[1,.3,.1],initialization='Identical saved step-zero LoRA tensors, fixed plan and RNG; fresh AdamW per arm.',prompt_schedule='one fixed prompt per update, round robin; control, not grouped production training'),
    arms=[dict(name='reference',mode='selective',preservation_weight=.01,learning_rate=1e-5),dict(name='smaller_step',mode='selective',preservation_weight=.01,learning_rate=3e-6),dict(name='matching_only',mode='selective',preservation_weight=0,learning_rate=3e-6),dict(name='reward_positive_control',mode='reward',preservation_weight=0,learning_rate=3e-6)],
    grouped_pilot_after_control=dict(ot_sample_policy='all_teachers',student_batch=8,accumulation_steps=[4,8],max_grad_norm=1,learning_rate='choose using controlled outcomes; no winner established',preservation_weight='choose using controlled outcomes; preserve units'),
    acceptance='Inspect same-batch loss/reward, parameter-component gradients and dot actual displacement, finite update-scale responses, then held-out reward/preservation. Do not select by clipping fraction alone.')
(HERE/'next-run.json').write_text(json.dumps(settings,indent=2)+'\n')
(HERE/'reproduce.txt').write_text('''All experiments use local CPU; no cloud resources or model downloads.
From this directory, use a Python environment with torch, numpy, geomloss, scipy,
matplotlib and pytest. Runtime versions are recorded in provenance.json.

python investigate.py
python mechanisms.py
python head_controls.py
python solver_check.py
python -m pytest -q test_analysis.py
python build_report.py

Prototype checks (additional installed diffusers, transformers, peft required):
cd prototype
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_investigation_regressions.py tests/test_controlled_diagnostic.py tests/test_variable_ot_training.py tests/test_variable_geometry_integrity.py tests/test_sampler_consistency.py tests/test_gradient_probe.py tests/test_clipping_diagnostic.py tests/test_training_precision.py tests/test_training_variant.py

The code expects the archived evidence at ../../review-training-20261203,
relative to this directory; investigate.py documents the resolved path.
Cached head embeddings are included under geometry-branch/analysis/pickscore_geometry/data.
The code patch is based on lhao/training-artifacts commit 5708a4e, not the older
pickscore-distillation branch. Do not apply it blindly to a different tree.
''')
print('Wrote report.html, investigation.png/pdf, next-run.json and reproduce.txt')
