"""Build a local scientific report directly from collected experiment artifacts."""
import datetime,html,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
def read(path,default=None):
 p=ROOT/path
 return json.loads(p.read_text()) if p.exists() else default
def esc(x):return html.escape(str(x))
def num(x,d=4):return 'pending' if x is None else f'{x:.{d}g}'
def table(headers,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def link(path,label=None):return f'<a href="{esc(path)}">{esc(label or path)}</a>'
def figure(path,caption):return f'<figure><img src="{esc(path)}"><figcaption>{esc(caption)}</figcaption></figure>'
def main():
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 matched=read('matched-vjp-summary.json');counter=read('collected/sample-pilot512/gated_local/always-on-first-update.json')
 hist=read('collected/main512/gated_local/history.json',[]);evaluation=read('heldout-evaluation.json')
 geom=read('main-geometry-stability.json');teacher=read('main-teacher-quality.json');drift=read('heldout-drift.json');transfer=read('subspace-transfer.json')
 human=read('main-human-agreement.json');headroom=read('main-feature-headroom.json');weighted=read('weighted-target-analysis.json');target_probe=read('target-probe-analysis.json')
 seen=read('training-seen-evaluation.json');newnoise=read('training-newnoise-evaluation.json');late=read('collected/main512/late-gradient.json')
 census=read('teacher-label-census-summary.json');ledger=read('budget-ledger.json');cleanup=read('cleanup-verification.json')
 roundtrip=read('collected/main512/adapter-roundtrip.json');sample=read('collected/sample-pilot512/sample-count-gradient-comparison.json')
 parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SPOT at 512px: diagnosis and controlled training</title>',
 '''<style>body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#1d2939;background:#f6f8fa}main{max-width:1120px;margin:32px auto;padding:0 24px 64px}h1{font-size:32px;line-height:1.2}h2{font-size:23px;margin-top:36px}h3{font-size:18px}p,li{max-width:1000px}.status{background:#e7eff8;padding:14px;border-left:4px solid #296c9e}.limit{background:#fff2db;padding:14px;border-left:4px solid #aa7515}.muted,figcaption{color:#526070;font-size:14px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #d5dce5;text-align:left;vertical-align:top}th{background:#e8eef5}img{max-width:100%;height:auto}figure{margin:24px 0}a{color:#155d98}code{font-size:.9em}details{margin-top:16px}summary{cursor:pointer;font-weight:600}</style><main>''',
 '<h1>SPOT at 512px: diagnosis and controlled training</h1>',
 f'<p class="muted">Generated {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}. All numbers below come from this run unless explicitly marked historical.</p>']
 status='Completed and cloud resources removed' if cleanup else ('Paired evaluation collected; cleanup pending' if evaluation else f'Experiment running; {len(hist)}/32 broad-training updates collected')
 parts.append(f'<p class="status">{esc(status)}</p>')
 parts.append('<h2>What has been established</h2><ul><li>The denoising trajectory strongly changes both the size and direction of actual OT parameter gradients. This is measured on identical 512px baseline images, not inferred from the rank of H<sub>c</sub>.</li><li>Activating LoRA only during the final two denoising timesteps gives a model whose cached-prefix derivative is correct. The same weights activated during all ten steps cause much more drift. A truncated derivative with always-on adapters is a different method.</li><li>Backtracking checks the actual OT-plus-preservation objective and full-feature drift before accepting an update. This makes a local stability claim testable; it does not guarantee population reward improvement or global objective decrease.</li></ul>')
 if evaluation:
  gain=evaluation['mean_pickscore_change'];ci=evaluation['prompt_bootstrap_95_ci']
  sentence='The paired confidence interval excludes zero.' if ci[0]>0 or ci[1]<0 else 'The paired confidence interval includes zero, so this run does not establish a mean preference-score improvement.'
  parts.append(f'<p class="status">Final paired PickScore change: <strong>{gain:+.5f}</strong>, 95% prompt-bootstrap CI [{ci[0]:+.5f}, {ci[1]:+.5f}], on {evaluation["prompts"]} prompts / {evaluation["images"]} images. {sentence} PickScore is also the training reward; this is not an independent human assessment.</p>')
  parts.append(f'<p><strong>Interpretation:</strong> the controlled run learns a small, consistent score improvement: {round(evaluation["fraction_prompts_improved"]*evaluation["prompts"])}/{evaluation["prompts"]} prompt means improve. The paired gallery shows very similar images, with small appearance changes. Stability is demonstrated on the checked samples; a substantial perceptual-quality improvement is not. The confidence interval describes prompt sampling within this development set, not variability across independent training runs.</p>')
  if drift:
   dc=drift['drift_coverage'];parts.append(f'<p>On the additional development images, the largest prompt-mean drift is {100*dc["max_prompt_normalized_drift"]:.3f}% of its original within-prompt feature variance; the largest individual drift is {100*dc["max_individual_normalized_drift"]:.3f}%. All measured prompt means remain below1% and individuals below5%. These development variance estimates use four seeds, so they are noisy; checked training-bank bounds are not population guarantees.</p>')
 else:parts.append('<p class="limit">The broad held-out result is pending. Favorable four-prompt pilot results are not evidence of generalization.</p>')
 if evaluation and target_probe:
  parts.append('<h2>Practical conclusions</h2>'+table(['Finding','What it means for training'],[
   ['Stable learning, small benefit','All32 accepted updates pass their batch/guard checks, but the mean development gain remains only about0.0076. Preserve the validated controls; do not call the overall preference-learning problem solved.'],
   ['The target can request lower preference','On four selected failure cases, changing the target reverses the actual parameter gradient and the sign of the score change. Audit and preference-weight targets before scaling.'],
   ['Generator gradients remain noisy','One image at update18 dominates gradient energy and contributes77% of the final Adam second-moment trace. Test robust per-image proposals and retain actual-objective acceptance. This has not yet been shown to improve broad gains.'],
   ['Local rank1 is stable and expected','Doubling local original anchors barely changes Hc, and the ideal synthetic Hc is itself rank1. Do not discard Hc just because it has one dominant eigenvalue.'],
   ['Global coverage is incomplete','U64 captures74% of development reward-gradient energy. Larger global rank or carefully scaled pooling merits a controlled training comparison; coverage alone is not proof of better learning.']]))
  parts.append('<p>These are multiple contributing mechanisms, not a single complete explanation. In particular, the historical256px teachers had substantial score headroom on almost every prompt, so today’s lower-target examples cannot explain all of the earlier weak result. The current experiment also has fewer training updates and prompts than the original large run.</p>')
 parts.append('<h2>Matched diagnosis: where the large gradients come from</h2>')
 rows=[]
 for key,title in [('full_to_tail_parameter_norm_ratio','Full-ten / final-two parameter-gradient norm'),('full_tail_parameter_cosine','Cosine between those parameter gradients'),('early8_backward_amplification','Backward signal amplification through first eight steps'),('last2_backward_amplification','Backward signal amplification through last two steps')]:
  r=matched[key];rows.append([title,num(r['median']),f'{num(r["min"])}–{num(r["max"])}'])
 parts.append(table(['Measurement','Median','Range'],rows))
 parts.append('<p>Eight fixed seeds across four training prompts; actual OT feature cotangents and identical baseline forward images. These are directional amplification measurements, not bounds on every possible generator Jacobian. Small eigenvalues of H<sub>c</sub> damp this cost; the metric is never inverted here.</p>')
 before=counter['before']['total'];ga=counter['gated_after'];aa=counter['always_on_after']
 parts.append('<h3>The same accepted weights, with two inference policies</h3>')
 parts.append(table(['Policy','Objective change','Full feature drift squared','Training PickScore change'],[
  ['LoRA active only final two timesteps',f'{100*(ga["total"]/before-1):+.3f}%',num(ga['feature_drift_squared']),'+0.00698'],
  ['Same weights active during all ten timesteps',f'{100*(aa["total"]/before-1):+.3f}%',num(aa['feature_drift_squared']),num(counter['always_on_mean_score_gain'])]]))
 parts.append(f'<p>Always-on inference causes {aa["feature_drift_squared"]/ga["feature_drift_squared"]:.1f}× the feature drift. Its PickScore rises more in this local example, while the combined objective worsens. This isolates adapter activation timing, not the result of a separate full-ten-gradient training run.</p>')
 fig,ax=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
 ax[0].bar(['Final 2','All 10'],[100*(ga['total']/before-1),100*(aa['total']/before-1)],color=['#277c6e','#c4643d']);ax[0].axhline(0,color='#666',lw=.7);ax[0].set_ylabel('Objective change from base (%)');ax[0].set_title('Same update, different activation')
 ax[1].bar(['Final 2','All 10'],[ga['feature_drift_squared'],aa['feature_drift_squared']],color=['#277c6e','#c4643d']);ax[1].set_ylabel('Mean squared feature drift');ax[1].set_title('Drift measured after the update')
 fig.savefig(ROOT/'activation-counterfactual.png',dpi=170);plt.close(fig)
 parts.append(figure('activation-counterfactual.png','Four-prompt matched counterfactual; lower objective and drift are better.'))
 parts.append('<h2>What changed in training</h2>'+table(['Component','Implementation'],[
 ['Images','512×512 SD1.5, ten DDIM steps, CFG 7.5; cached SDXL teacher JPEGs reused without new SDXL generation.'],
 ['LoRA','Rank 8; active only final two denoising timesteps at training AND inference. Earlier original-model prefixes cached.'],
 ['Gradient check','Directional finite differences of actual image-to-OT objective: best relative error 1.04% in expanded-anchor pilot; exact forward replay required.'],
 ['OT solver','FP64 converged, debiased entropic OT; marginals checked; self-coupling derivatives retained on both sides.'],
 ['Optimizer','AdamW proposal, actual-objective backtracking; reject restores parameters AND moments/counter. Uphill momentum gets a checked preconditioned-gradient proposal.'],
 ['Preservation','Original outside-U penalty, λ=0.01; additional full-feature drift checks: 1% of within-prompt variance for checked means, 5% per batch image. Eight training guard prompts, two images each.'],
 ['Pooling ablation','Unit-trace Hc pooling with each prompt trace restored. OT couplings stay within each prompt; four prompt losses are averaged per update. Trace matching does not match actual gradient scale or the balance against preservation.'],
 ['Deployment check','Exported safetensors reloaded into a fresh base pipeline with the timestep gate; pilot image and feature errors exactly zero.']]))
 parts.append('<p>The final two are <strong>denoising timesteps</strong>, not two UNet layers. Simply changing the backward horizon while keeping adapters active throughout sampling does not implement this model.</p>')
 parts.append('<p>Hc is used through its positive-semidefinite square root in the transport cost; it is not inverted. Tiny eigenvalues weaken pressure in those directions. The measured large parameter gradients arise after applying the image generator’s backward map; this is distinct from the weak-direction drift concern.</p>')
 resolution=read('resolution-baseline-comparison.json')
 if resolution:
  parts.append('<h3>The512px baseline is a different starting point</h3>'+table(['Same96 development prompts','Unadapted mean PickScore'],[
   ['Historical256px SD1.5',f'{resolution["historical_256_mean"]:.4f}'],['Current512px SD1.5',f'{resolution["current_512_mean"]:.4f}'],
   ['Difference',f'{resolution["mean_difference"]:+.4f}']]))
  parts.append('<p>Both runs use the same named SD1.5 and PickScore revisions, ten sampling steps, CFG7.5 and strict FP32 settings. Noise seeds, runtime and implementation versions differ. This is a same-prompt historical baseline comparison, not an isolated resolution effect, not a LoRA gain, and not independent human quality evidence.</p>')
 pilot_rows=[]
 for folder,variant,title in [('pilot512','gated_local','Local Hc, final2'),('pilot512','gated_pooled','Pooled Hc, final2'),('gate4-pilot512','gated4_local','Local Hc, final4')]:
  for row in read(f'collected/{folder}/{variant}/history.json',[]):
   if row['after'] is None:continue
   trial=next(t for t in row['trials'] if t['scale']==row['accepted_scale'])
   pilot_rows.append([title,row['step']+1,num(row['after']['total']),num(row['after']['feature_drift_squared']),f'{trial["mean_score_change"]:+.5f}'])
 parts.append('<h3>Other executed GPU pilot arms</h3>'+table(['Arm','Update','Its objective','Full feature drift squared','Training PickScore gain'],pilot_rows))
 parts.append('<p>These arms share four prompts,16 source images per prompt and the full teacher banks. Local-final2 versus local-final4 uses the same objective; final4 produced more local score gain and more drift. Pooled Hc defines a different objective, so its lower raw loss cannot be compared directly to the local loss. None of these pilots establish broad preference gains. Final2 was selected for lower drift and cheaper gradients, allowing broader prompt coverage.</p>')
 parts.append('<h2>Actual scale and sample sufficiency</h2>'+table(['Quantity','Current broad run','Historical later large run'],[
 ['Training prompts','128','1,000'],['Students differentiated per prompt','16','17–32, matched to teacher count'],['Prompts per update','4','4'],['Updates','32','250'],['Image VJPs','2,048','29,773'],['Resolution','512','256'],['Geometry','All teachers +16 originals; first32 prompts have ≥32 originals and64 total anchors','64 total anchors per prompt']]))
 parts.append('<p class="limit">This is a much broader test than the four-prompt pilots, but it is not matched to the original 1,000-prompt training scale. It cannot rule out benefits from more updates, more prompts, or larger source banks. Available global GPU quota is one device; the time limit binds before the $30 budget.</p>')
 parts.append('<p>Prompt selection uses a deterministic shuffle within a text-reviewed eligible pool, preserving the original train/development split. No images or scores were used to choose this primary subset. It is not a representative random sample of all1,000 original training prompts.</p>')
 old=read('historical-full-corpus-check.json')
 if old:
  parts.append(f'<p><strong>The original full corpus supplies an additional scale check:</strong> across1,000 prompts with64 anchors each, the median leading local eigenvalue held {100*old["local_top_eigenvalue_fraction"]["median"]:.2f}% of Hc trace. The near-one-dimensional metric is therefore not a four-prompt artifact. In the original256px setup, teachers averaged {old["source_reward_separation"]["train"]["teacher_minus_original_mean"]:.3f} PickScore points above the student, with positive gaps on99.4% of training prompts. Its weak trained gains cannot be explained simply by an absence of teacher-score headroom.</p>')
  parts.append('<p>The original report also estimated78.69% held-out gradient-energy coverage at global rank64 and84.08% at rank128. That supports testing global-rank coverage, but is not a trained-model result. Resolution and sampled prompt distributions differ from this new run.</p>')
 parts.append(f'<p>On the expanded four-prompt pilot, the 16-versus-32-student parameter-gradient cosine is {sample["parameter_gradient_cosine"]:.3f}; disjoint 16-image halves have cosine {sample["full32_disjoint_half_gradients"]["cosine"]:.3f}. Thus the update direction still has substantial sampling variation. More stable Hc estimation does not imply a converged LoRA gradient.</p>')
 if geom:
  s=geom.get('local_summary',{});parts.append(table(['Within-prompt geometry check','Mean','Maximum'],[[k,num(v['mean']),num(v['max'])] for k,v in s.items()]))
  parts.append(table(['Local metric across128 prompts','Mean','Median'],[[k,num(v['mean']),num(v['median'])] for k,v in geom.get('local_metric_summary',{}).items()]))
  global_geometry=geom.get('full_global_geometry',{})
  if global_geometry:
   parts.append(table(['Global subspace rank','Training gradient energy captured'],[[k,f'{100*v:.2f}%'] for k,v in global_geometry['energy_by_rank'].items()]))
   parts.append(f'<p>Global participation ratio: {global_geometry["participation_ratio"]:.3f}. Global top-eigenvalue trace fraction: {100*global_geometry["top_eigenvalue_trace_fraction"]:.2f}%. Local mean-gradient fractions decompose the uncentered second moment Hc into a mean outer product plus gradient covariance.</p>')
  parts.append(table(['Prompts fitting U','Reference energy captured','Other training-prompt energy captured','Relative H difference'],[[r['training_prompts'],num(r['reference_gradient_energy_captured']),num(r['other_training_prompts_energy_captured']),num(r['relative_H_difference'])] for r in geom['global_prompt_count_checks']]))
  parts.append('<p>Reference means the full empirical training bank, not population truth. Other training prompts are excluded from each smaller fit, but are not the held-out development set.</p>')
 else:
  small=read('sample-pilot-geometry-stability.json');s=small['local_summary']
  parts.append(f'<p>Four-prompt check: doubling original anchors from16 to32+ changes Hc by {100*s["relative_frobenius_difference"]["mean"]:.3f}% on average, with a mean leading-direction angle of {s["dominant_direction_angle_degrees"]["mean"]:.3f}°. The broader128-prompt geometry check is pending.</p>')
 if transfer:
  parts.append('<h3>Global directions on separate development prompts</h3>')
  fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
  for rank,color in [(64,'#277c6e'),(128,'#396fa5'),(256,'#9a5d89')]:
   rr=[r for r in transfer['summary'] if r['rank']==rank];x=[r['training_prompts'] for r in rr]
   ax.plot(x,[100*r['mean_development_energy_fraction'] for r in rr],'.-',color=color,label=f'Rank {rank}')
   ax.fill_between(x,[100*r['min'] for r in rr],[100*r['max'] for r in rr],alpha=.14,color=color)
  ax.set(xlabel='Training prompts fitting H and U',ylabel='Development reward-gradient energy\ncaptured (%)',xticks=[16,32,64,128]);ax.grid(alpha=.2);ax.legend()
  fig.savefig(ROOT/'subspace-transfer.png',dpi=170);plt.close(fig)
  parts.append(figure('subspace-transfer.png','Eight random training subsets per size below128; shaded bands are observed min/max, not confidence intervals. All fits exclude the96 development prompts.'))
  parts.append('<p>The actual rank64 subspace fitted on128 prompts captures74.33% of original development reward-gradient energy, compared with92.99% of its training-anchor energy. Rank128 captures78.99% on development; rank256 captures87.37%. The higher-rank numbers are CPU coverage checks, not trained-model comparisons. Increasing rank also changes the cost normalization unless explicitly controlled.</p>')
  parts.append('<p>Thus outside-U is not purely irrelevant to preference: useful reward sensitivity remains there. This can make preservation compete with transfer. Coverage does not measure how accessible those directions are through the generator.</p>')
 parts.append('<h2>Broad training and paired evaluation</h2>')
 if hist:
  accepted=[r for r in hist if r['accepted_scale'] is not None];parts.append(table(['Collected updates','Accepted','Distinct trained prompts','Differentiated images'],[[len(hist),len(accepted),len({p for r in hist for p in r['prompt_ids']}),sum(len(r['gradient_images']) for r in hist)]]))
  fig,ax=plt.subplots(2,2,figsize=(10,6.4),layout='constrained');steps=np.arange(1,len(hist)+1)
  decreases=[100*(1-r['after']['total']/r['before']['total']) if r['after'] else 0 for r in hist]
  ax[0,0].bar(steps,decreases,color='#277c6e');ax[0,0].set_ylabel('Batch objective decrease (%)')
  ax[0,1].plot(steps,[r['gradient_norm'] for r in hist],'.-');ax[0,1].set_yscale('log');ax[0,1].set_ylabel('Aggregate parameter-gradient norm')
  ax[1,0].plot(steps,[r['learning_rate'] for r in hist],'.-');ax[1,0].set_yscale('log');ax[1,0].set_ylabel('Proposal learning rate')
  ax[1,1].plot(steps,[r.get('gradient_agreement',{}).get('within_prompt_sample_halves_cosine',float('nan')) for r in hist],'.-');ax[1,1].axhline(0,color='#666',lw=.7);ax[1,1].set_ylabel('Disjoint image-half gradient cosine')
  for a in ax.flat:a.set_xlabel('Update');a.grid(alpha=.2)
  fig.savefig(ROOT/'training-diagnostics.png',dpi=170);plt.close(fig)
  parts.append(figure('training-diagnostics.png','Batches contain different prompts. Per-update decrease compares before/after on that same batch; it is not a global objective learning curve. Image-half agreement is conditional on each empirical OT coupling.'))
 else:parts.append('<p>Broad training artifacts have not yet been collected.</p>')
 if evaluation:
  parts.append(table(['Evaluation measurement','Result'],[[k,num(evaluation[k])] for k in ['mean_pickscore_change','median_prompt_change','fraction_prompts_improved','paired_image_win_fraction','mean_feature_drift_squared']]))
  deltas=[r['mean_delta'] for r in evaluation['prompt_results']];fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained');ax.hist(deltas,bins=20,color='#347dab');ax.axvline(0,color='#333',ls='--');ax.set_xlabel('Paired mean PickScore change per prompt');ax.set_ylabel('Prompts');fig.savefig(ROOT/'heldout-score-distribution.png',dpi=170);plt.close(fig)
  parts.append(figure('heldout-score-distribution.png','Each prompt contributes four paired seeds. Confidence intervals resample prompts, keeping their seeds together.'))
 if drift:
  parts.append(table(['Final drift decomposition / coverage','Equal-prompt mean'],[[k,num(v)] for k,v in drift['equal_prompt_means'].items()]))
  dm=drift['equal_prompt_means']
  if 'outside_U_linearized_gain' in dm:
   parts.append(f'<p>Of measured squared feature movement, {100*dm["weak_inside_U_drift_squared"]/dm["feature_drift_squared"]:.2f}% lies in weak local directions inside U and {100*dm["outside_U_drift_squared"]/dm["feature_drift_squared"]:.2f}% outside U. The latter is already penalized, yet contributes {100*dm["outside_U_linearized_gain"]/dm["linearized_score_gain"]:.2f}% of the net linearized reward gain. The full linearization predicts {dm["linearized_score_gain"]:+.6f}, versus the actual {dm["actual_score_gain"]:+.6f}. This is a descriptive decomposition, not a causal penalty ablation. It cautions against treating all outside-U movement as useless or attributing the entire failure to unpenalized weak local directions.</p>')
  parts.append(table(['Alternative rank of training-fitted U','Held-out reward-gradient energy captured'],[[k,f'{100*v:.2f}%'] for k,v in drift.get('alternative_training_subspace_rank_energy',{}).items()]))
  parts.append('<p>Alternative-rank coverage is a post-training CPU diagnostic using training-fitted directions; it is not evidence that training at a higher rank improved the model.</p>')
  parts.append('<p>Weak inside-U means orthogonal to the leading local eigenvector, not exactly unpenalized. Held-out local gradients are computed only for post-training analysis. Variance estimates from four held-out seeds are noisy.</p>')
 if seen and newnoise:
  parts.append('<h3>Same training prompts, different image seeds</h3>'+table(['Seed set','Prompts / images','Mean paired gain','95% prompt-bootstrap CI'],[
   [title,f'{r["prompts"]} / {r["images"]}',f'{r["mean_pickscore_change"]:+.5f}',str([round(v,5) for v in r['prompt_bootstrap_95_ci']])] for title,r in [('Seeds used in gradients',seen),('Seeds used only in original geometry',newnoise)]]))
  parts.append('<p>The second seed set was excluded from gradient updates, but its original features contributed to geometry. It is a conditional noise-generalization probe on trained prompts, not an entirely held-out test.</p>')
 if (ROOT/'heldout-paired-gallery.jpg').exists():
  parts.append('<details><summary>Paired512px held-out examples</summary>'+figure('heldout-paired-gallery.jpg','First six predeclared held-out prompts, first seed each. Original and trained images use identical noise; no selection by score.')+'</details>')
 parts.append('<p>Evaluation uses96 original development prompts ×4 paired seeds. These prompts are excluded from this run’s geometry and fitting, but were used in earlier investigations; they are not an untouched final benchmark. The final checkpoint is predeclared. No human preference claim follows from PickScore alone.</p>')
 parts.append('<h2>Teacher target audit</h2>')
 orig=census['original1000_training_banks'];cur=census['current128_training_banks']
 parts.append(table(['Teacher bank','Unique images','Ever observed winning a source comparison','Fraction'],[['Original1,000 training prompts',orig['unique_images'],orig['ever_won'],f'{100*orig["ever_won_fraction"]:.2f}%'],['Current128 training prompts',cur['unique_images'],cur['ever_won'],f'{100*cur["ever_won_fraction"]:.2f}%']]))
 parts.append('<p>The complete source audit covers959,040 rows in645 shards. All851,293 decisive labels agree with their winner UID. The selected bank is a set of SDXL candidates, not a human-winner-only distribution. Original opponents differ from our generated SD1.5 samples, so source losses do not prove the teachers are worse than this student. Historical DPO labels were frozen PickScore comparisons within teacher banks, not these human labels.</p>')
 if teacher:parts.append(table(['Current teacher quality diagnostic','Result'],[[k,num(teacher[k])] for k in ['uniform_mean_teacher_gap','uniform_fraction_prompts_with_positive_gap','illustrative_tilt_mean_teacher_gap','prompts_without_observed_human_winner']]))
 if human:parts.append(table(['Frozen PickScore versus source human choices','Result'],[[k,num(human[k])] for k in ['prompts_with_eligible_comparisons','source_comparisons','comparison_weighted_pickscore_agreement','equal_prompt_pickscore_agreement','unique_pair_majority_agreement']]))
 if human:parts.append('<p>This agreement check uses only source comparisons whose two images are both in our teacher banks. PickScore may have trained on related Pick-a-Pic data; this is not an independent human benchmark.</p>')
 parts.append('<p>Any winner-weighted teacher tilt reported here is a CPU target analysis, not a GPU-trained improvement. It retains all teacher support and limits weight concentration. The primary GPU run retains uniform teacher targets to isolate optimizer changes.</p>')
 if weighted:
  parts.append('<h3>Does the transport target point toward higher preference?</h3>')
  parts.append(table(['Fixed target policy','Mean target score gap','Prompts with lower target mean','Prompts with negative mean initial reward direction','Reward-increasing image directions'],[
   [name,f'{r["mean_target_score_gap"]:+.4f}',r['negative_target_mean_gap_prompts'],r['negative_mean_reward_direction_prompts'],f'{100*r["mean_fraction_reward_increasing_source_directions"]:.2f}%'] for name,r in weighted['policies'].items()]))
  parts.append('<p>All128 training prompts,16 original source images each, identical frozen H/U/Hc. These are CPU feature-space directions at the original model, before a generator Jacobian or optimizer. Exponential preference weights retain positive support and an effective sample size of at least half the bank. Reward-weighted original SD1.5 targets change the target family; they are a self-distillation variant, not proof that SDXL targets are unnecessary.</p>')
  if not target_probe:parts.append('<p>The separate proposed GPU target probe uses four predeclared failure-case prompts, one matched update per arm, and the original model. Its narrow selection must not be confused with the broad primary run.</p>')
 if target_probe:
  parts.append('<h3>Matched GPU target-design test</h3>')
  parts.append(table(['Target policy','Accepted proposal scale','Change in its own objective','Training-seed PickScore change','Geometry-only-seed PickScore change'],[
   [r['variant'],str(r['accepted_scale']),f'{100*(r["objective_after"]/r["objective_before"]-1):+.3f}%',
    f'{r["score_results"].get("training",{}).get("mean_score_change",0):+.6f}',
    f'{r["score_results"]["geometry_only_noise"]["mean_score_change"]:+.6f}'] for r in target_probe['arms']]))
  parts.append('<p>Four predeclared prompts with lower-scoring uniform teacher means; same original model, frozen128-prompt geometry,16 source images per prompt, learning rate2.5×10⁻⁵, and one update per arm. Preferred-available targets use fixed score tilts with effective sample size at least half the bank, choosing the higher-scoring tilted distribution from cached SDXL or original SD1.5 samples. This changes target weights and potentially model family.</p>')
  parts.append('<p>Four additional seeds per prompt were excluded from the gradient updates but contributed original geometry anchors. These are deliberately selected failure cases, not a population effectiveness test. Each arm has a different objective; their raw objective values cannot be compared directly. PickScore gains do not establish independent human preference improvement.</p>')
  parts.append(f'<p>Saved-feature audit passed={target_probe["passed"]}; maximum recomputed objective error {target_probe["max_recomputed_objective_error"]:.3g}; shared-forward VJPs matched independent forwards before either update was applied.</p>')
  if 'matched_initial_parameter_gradient_cosine' in target_probe:
   families={name:sum(c['target_family']==name for c in target_probe['target_choices'].values()) for name in ['SDXL','original_SD1.5']}
   parts.append(f'<p>The two initial LoRA gradients have cosine {target_probe["matched_initial_parameter_gradient_cosine"]:.4f}: they point almost oppositely even with identical H/U/Hc and generator weights. The preferred policy selected tilted SDXL banks for {families["SDXL"]} prompts and tilted original SD1.5 banks for {families["original_SD1.5"]}. Uniform-target updates lowered mean scores on all four prompts, while the preferred-target updates raised them on all four, for both the training seeds and the additional geometry-only seeds. This demonstrates a correctable target-design failure in the selected cases; it does not explain every historical weak gain or establish broad success of the replacement.</p>')
 if headroom:
  parts.append('<h2>Does the feature-space objective have useful room to improve?</h2>')
  oracle_rows=[]
  for mixing,r in headroom.items():
   last=r['oracle_history'][-1] if r['oracle_history'] else None
   oracle_rows.append([mixing,len(r['oracle_history']),num(r['initial']['total']),num(last['objective']) if last else 'No accepted step',num(last['score_gain']) if last else '0',num(np.mean([x['mean_descent_reward_cosine'] for x in r['direction_checks']]))])
  parts.append(table(['Pooled-metric fraction','Accepted feature iterations','Initial objective','Final objective','Mean PickScore gain','Initial descent / reward cosine'],oracle_rows))
  parts.append('<p>This CPU probe moves feature coordinates directly inside U under the same1% prompt-mean and5% individual full-feature drift limits. It demonstrates feasible feature-space headroom, not an image-generating adapter, an optimum, or matched LoRA optimization effort. Pooling changes the empirical objective and gradient scale even with trace matching.</p>')
 parts.append('<h2>What this suggests changing</h2><ol><li>Use actual-objective acceptance and measured drift limits. A regularizer is a soft cost, and its gradient is initially zero at the reference; clipping raw gradients does not bound Adam’s image-space movement.</li><li>If using a final-two gradient, train and deploy a truly timestep-gated adapter. Preserve the gate in evaluation and exports.</li><li>Keep Hc unless an ablation demonstrates a better cost. Its near-one-dimensional signal is stable in the sampled banks. Pooling can add shared directions, but also changes the objective and effective penalty balance.</li><li>Track target headroom, gradient disagreement, accepted step size, and held-out gain separately. More anchors may stabilize Hc while leaving the LoRA update noisy.</li><li>Use a larger, independently evaluated run only after the stability checks and paired benefit justify it. This limited run cannot settle the full scaling question.</li></ol>')
 parts.append('<h2>Why the synthetic experiments were easier</h2>'+table(['Property','Synthetic code / protocol','Real-image experiment'],[
  ['Teacher construction','Teacher content is explicitly tilted toward higher true utility; nuisance styles are independent.','Uniform cached SDXL candidates are not a preference-selected distribution.'],
  ['Geometry','True utility is bilinear with a fixed hidden low-rank subspace. For a fixed prompt its ideal gradient is constant, so ideal Hc is exactly rank1.','Local Hc is nearly rank1, but global U misses measurable reward sensitivity on new prompts.'],
  ['Generator','Small vector diffusion with velocity prediction; all model weights trained through its reverse trajectory.','SD1.5 LoRA, latent denoising, VAE, and a separate image encoder; measured trajectory amplification and gradient disagreement.'],
  ['Training exposure','Published final ablations use400 updates and four paired seeds across a penalty grid.','Current controlled run completed32 updates on128 prompts; it is not an exposure-matched reproduction.'],
  ['Evaluation','True utility and true nuisance complement are known; reported curves compare preservation/utility tradeoffs.','PickScore is both the training preference model and the primary score; human preference remains unverified.']]))
 parts.append('<p>A rank1 local metric alone cannot explain the synthetic-to-real gap: the ideal synthetic metric itself has that rank. For a linear reward gradient g, the local cost is proportional to (gᵀ(x−y))², which matches scalar utility differences. Whether that transfer improves preference depends on the target distribution and on the generator realizing the requested feature movement.</p>')
 parts.append('<p>Covariance-normalized preservation is implemented and CPU derivative-tested, but its GPU training comparison was not run. Adaptive preservation, Gauss–Newton and Jacobian null-space updates were not tested. The executed drift control uses explicit checks on a finite set of samples; it is not a solved constrained trust-region problem.</p>')
 parts.append('<h3>Priority for the next training run</h3><ol><li>Retain actual-objective backtracking, full-feature drift checks, exact gradient checks, and the exported timestep gate. These passed the executed tests.</li><li>Compare uniform teacher targets against a bounded preference-weighted target policy on a broader, fixed prompt set. Monitor per-prompt target headroom; matching a lower-reward target can correctly optimize OT while lowering preference.</li><li>Test per-image robust gradient aggregation before Adam, alongside the same acceptance checks. A single later image dominates the optimizer second moment even after gating; ordinary global norm clipping did not activate in this run. This is a proposed intervention, not a demonstrated fix.</li><li>Compare final-two versus final-four gated training, with matched exposure and held-out evaluation. The four-prompt pilot supports a benefit/drift tradeoff but cannot choose a broad winner.</li><li>Test larger global U or controlled local/global Hc mixing while matching cost scale and preservation strength. Higher rank improves measured gradient coverage, but no broad training benefit has been shown. Increasing local anchor counts alone will not remove the stable rank1 structure.</li></ol>')
 parts.append('<h2>Verification, budget and artifacts</h2>')
 rt='pending' if roundtrip is None else str(roundtrip.get('passed'))
 parts.append(table(['Check','Status'],[['CPU numerical and optimizer tests','19 passed before broad run'],['Weighted-target numerical checks','3 passed locally and in VM runtime'],['Actual gated2 objective derivative','Best directional error1.04%'],['Pilot adapter export/reload','Exact image and feature equality on two seeds'],['Final adapter export/reload',rt],['Cloud cleanup','Verified' if cleanup else 'Pending']]))
 if roundtrip and roundtrip.get('passed'):
  parts.append('<p>Final broad-run adapter: '+link('collected/main512/gated_local/adapter/pytorch_lora_weights.safetensors','safetensors weights')+'. Use it with '+link('collected/main512/gated_local/adapter/inference-policy.json','the recorded inference policy')+' and '+link('gated_sampling.py','the gated sampling helper')+'. These are the uniform-target primary-run weights; the four-prompt target-test adapters are separate diagnostic artifacts. Loading the weights with all-ten-step activation changes the evaluated model.</p>')
 audit=read('training-artifact-audit.json')
 if audit:parts.append(f'<p>CPU artifact audit passed={audit["passed"]}: {audit["updates"]} updates, {audit["accepted"]} accepted; maximum recomputed objective/metric error {audit["max_recomputed_metric_error"]:.3g}. Accepted batch and guard feature tensors satisfy the recorded drift bounds; Adam counters agree with accepted updates.</p>')
 if audit and audit.get('gradient_diagnostic_means'):
  ag=audit['gradient_diagnostic_means']
  parts.append(table(['Gradient diagnostic averaged over collected updates','Feature space','LoRA parameter space'],[
   ['Five-image share of squared gradient norms',f'{100*ag["feature_top5_energy_fraction"]:.2f}%',f'{100*ag["parameter_top5_energy_fraction"]:.2f}%'],
   ['Mean cross-prompt cosine',num(ag['feature_cross_prompt_cosine_mean']),num(ag['parameter_cross_prompt_cosine_mean'])],
   ['Disjoint image-half cosine',num(ag['feature_image_halves_cosine']),num(ag['parameter_image_halves_cosine'])]]))
  parts.append('<p>Feature sums describe a hypothetical common translation in feature coordinates. Parameter sums are actual LoRA gradients. This is an observed generator-induced concentration and disagreement diagnostic, not a Jacobian operator-norm bound. The image halves share empirical OT couplings.</p>')
 if audit and audit.get('target_gap_groups'):
  parts.append('<h3>Actual updates by teacher-score headroom</h3>'+table(['Prompt group','Prompt updates','Mean score change during its update','Fraction with score increase'],[
   [name,r['prompt_updates'],f'{r["mean_score_change_this_update"]:+.6f}',f'{100*r["fraction_score_increasing_updates"]:.1f}%'] for name,r in audit['target_gap_groups'].items()]))
  parts.append('<p>These are within-update changes on the current training batch, not final-checkpoint evaluation. Each update jointly fits four prompts. The grouping is descriptive; the separate fixed-geometry CPU directions and matched target probe address the target-design explanation more directly.</p>')
  rej=audit['line_search_rejections'];parts.append(f'<p>Backtracking rejected {rej["rejected_trials"]} of {rej["candidate_trials"]} candidate proposals; {rej["insufficient_objective_decrease"]} failed objective decrease, {rej["failed_batch_mean_drift"]} failed batch-mean drift, {rej["failed_guard_mean_drift"]} failed guard-mean drift, and {rej["failed_batch_individual_drift"]} failed individual drift. A proposal can fail multiple checks.</p>')
 outlier=read('late-gradient-outlier.json');moments=read('optimizer-concentration.json')
 if outlier:
  parts.append(f'<p><strong>A later outlier remains even with final-two gating:</strong> at update18, one of64 images contributed {100*outlier["feature_gradient_energy_fraction"]:.2f}% of feature-gradient energy but {100*outlier["parameter_gradient_energy_fraction"]:.2f}% of parameter-gradient energy. Its observed directional VJP amplification was {outlier["directional_vjp_amplification"]:.1f}×. The accepted update still decreased the actual objective and reduced that image’s feature drift squared from {outlier["feature_drift_squared_before"]:.4f} to {outlier["feature_drift_squared_after"]:.4f}.</p>')
 if moments:
  m=moments['largest_contribution'];parts.append(f'<p>At checkpoint{moments["updates"]}, update{m["update"]} accounts for {100*m["fraction_of_final_second_moment_trace"]:.2f}% of Adam’s aggregate second-moment trace, reconstructed from accepted gradients and checked against saved optimizer tensors. This is not the effective learning rate of every coordinate. It motivates testing robust per-image gradient proposals with the same actual-objective checks; that clipping ablation has not been run.</p>')
 if late:parts.append(f'<p>Trained-checkpoint directional derivative probe: passed={late["passed"]}; best relative error {100*min(r["relative_error"] for r in late["checks"]):.2f}%, on four training prompts ×four source images with frozen main geometry.</p>')
 parts.append(f'<p>One on-demand g2-standard-8/L4, obtained using retries. Recorded VM+disk+IPv4 estimate: ${ledger["hourly_vm_disk_ip_usd"]:.3f}/hour, maximum nine-hour allocation ${ledger["max_vm_disk_ip_usd"]:.2f}, before small network charges. '+(f'Final estimated VM+disk+IPv4 cost ${ledger["estimated_vm_disk_ip_usd"]:.2f}. ' if 'estimated_vm_disk_ip_usd' in ledger else '')+'Budget $30. These are rate-based estimates, not a verified invoice.</p>')
 paths=['main-run-plan.json','matched-vjp-summary.json','sample-pilot-geometry-stability.json','main-geometry-stability.json','subspace-transfer.json','resolution-baseline-comparison.json','historical-full-corpus-check.json','teacher-label-census-summary.json','main-teacher-quality.json','main-human-agreement.json','main-feature-headroom.json','weighted-target-analysis.json','target-probe-plan.json','training-artifact-audit.json','late-gradient-outlier.json','optimizer-concentration.json','heldout-evaluation.json','heldout-drift.json','training-seen-evaluation.json','training-newnoise-evaluation.json','collected/main512/gated_local/history.json','collected/main512/gated_local/adapter/inference-policy.json','collected/main512/adapter-roundtrip.json','collected/main512/late-gradient.json','collected/runtime/provenance.json','budget-ledger.json','cleanup-verification.json','gpu512_train.py','spot_controls.py','gated_sampling.py','gpu512_evaluate.py','../../synthetic/world.py','../../synthetic/models.py','../../synthetic/transport.py','../synthetic-compact-v2/synthetic_section.tex']
 paths.extend(['target-probe-analysis.json','gpu512_target_probe.py','weighted_target_controls.py','analyze_target_probe.py','gpu512_late_gradient.py','followup-phases.json'])
 parts.append('<details><summary>Machine-readable evidence and executed code</summary><ul>'+''.join('<li>'+link(p)+'</li>' for p in paths if (ROOT/p).exists())+'</ul></details>')
 parts.append('<details><summary>Baseline512px examples</summary>'+figure('baseline-gallery.png','First two seeds of the first four pilot prompts; not selected by score. These examples do not establish aggregate visual quality.')+'</details></main></html>')
 (ROOT/'spot512-report.html').write_text('\n'.join(parts));print(str(ROOT/'spot512-report.html'))
if __name__=='__main__':main()
