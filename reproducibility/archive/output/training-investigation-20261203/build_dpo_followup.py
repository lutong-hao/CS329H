"""Build the standalone follow-up figure and evidence report."""
from pathlib import Path
import gzip
import json
import html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'review-training-20261203-v2/results/public1k-debug-2026-12-03'
signal = json.loads((HERE/'dpo-signal-analysis.json').read_text())
cpu = json.loads((HERE/'dpo-cpu-control.json').read_text())
path = next(ROOT.glob('*dpo*/train.jsonl'))
train = [json.loads(s) for s in path.read_text().splitlines()]
path = next(ROOT.glob('*pres1e-2*/evaluation.jsonl.gz'))
with gzip.open(path, 'rt') as f:
    rows = [json.loads(s) for s in f]
teacher, student, tw, sw = [], [], [], []
for row in rows:
    values={0:0.};labels={}
    for p in row['local_metric_reward_check']['records']:
        labels[p['left']],labels[p['right']] = p['left_label'],p['right_label']
        if p['left']==0:values[p['right']]=-p['reward_difference']
    t=np.array([values[i] for i in values if labels[i].startswith('teacher-')])
    s=np.array([values[i] for i in values if labels[i].startswith('original-')])
    teacher.extend(t-t.mean());student.extend(s-t.mean())
    tw.extend([1/(len(rows)*len(t))]*len(t));sw.extend([1/(len(rows)*len(s))]*len(s))

plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
fig, ax=plt.subplots(1,3,figsize=(14.5,4.8))
x=np.arange(1,len(train)+1);loss=np.array([r['loss'] for r in train])
ax[0].plot(x,loss,color='#a5b5c9',lw=.7,alpha=.6)
ax[0].plot(np.arange(13,239),np.convolve(loss,np.ones(25)/25,'valid'),color='#245a8d',lw=2,label='25-update mean')
ax[0].axhline(np.log(2),color='#4d4d4d',ls='--',lw=1,label='Initial loss: log(2)')
ax[0].set(title='Real run: weak transfer to new prompts',xlabel='Optimizer update',ylabel='DPO loss before update',ylim=(.61,.77))
ax[0].legend(frameon=False,fontsize=8,loc='lower left')
ax[0].text(.03,.96,'1,000 prompts, each visited once',transform=ax[0].transAxes,va='top',fontsize=9)

for beta,color,label in [(5000,'#245a8d','Production β=5,000'),(500,'#b86819','Control β=500')]:
    runs=[r for r in cpu['runs'] if r['beta']==beta and r['learning_rate']==1e-5]
    xx=[a['step'] for a in runs[0]['records']]
    yy=np.array([[a['loss'] for a in r['records']] for r in runs])
    ax[1].plot(xx,yy.mean(0),color=color,lw=2,label=label)
    ax[1].fill_between(xx,yy.min(0),yy.max(0),alpha=.15,color=color)
ax[1].set(yscale='log',title='CPU wiring control: fixed pair is learnable',xlabel='Repeated-pair update',ylabel='DPO loss (log scale)')
ax[1].legend(frameon=False,fontsize=8,loc='upper right')
ax[1].text(.03,.04,'Random tiny UNet · LR 10⁻⁵\nThree seeds · not an SD1.5 quality test',transform=ax[1].transAxes,fontsize=9)

bins=np.linspace(-9,5,36)
ax[2].hist(teacher,bins,weights=tw,color='#30806c',alpha=.65,label='Teacher images')
ax[2].hist(student,bins,weights=sw,color='#b86819',alpha=.65,label='Original student images')
ax[2].set(title='The preferences omit the quality gap',xlabel="PickScore − that prompt’s teacher mean",ylabel='Prompt-weighted fraction per bin',xlim=(-9,5))
ax[2].legend(frameon=False,fontsize=8,loc='upper left')
ax[2].text(.03,.74,'Teachers win 98.8% of\nwithin-prompt comparisons',transform=ax[2].transAxes,fontsize=9)
fig.suptitle('Why the tiny DPO gain needs a stronger diagnostic',fontsize=15,y=.99)
fig.text(.5,.015,'Source: reviewed GitHub logs + new CPU controls. Right panel: 200 development prompts, four student samples each.',ha='center',fontsize=9,color='#555')
fig.tight_layout(rect=(0,.055,1,.94))
fig.savefig(HERE/'dpo-followup.png',dpi=180)
fig.savefig(HERE/'dpo-followup.pdf')

report='''<!doctype html><html lang="en"><meta charset="utf-8"><title>DPO weak-gain investigation</title>
<style>body{font:17px/1.55 system-ui,sans-serif;max-width:1050px;margin:40px auto;padding:0 24px;color:#172333}h1{line-height:1.2}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccd4dc}img{width:100%}code{font-size:14px}li{margin:9px 0}.limit{background:#edf2f7;padding:15px}</style>
<h1>The DPO gain is real evidence of a weak baseline, not yet evidence of a broken loss</h1>
<p>Reviewed branch <code>lhao/training-artifacts</code>, commit <code>29aee47531d690da3282b6b059d69261be09bd94</code>, December 3, 2026. Its newest changes document a separately shared dataset; the training implementation is unchanged from <code>5708a4e</code>. The reported final DPO gain +0.01382, CI [+0.00119,+0.02588], came from the user; its final raw evaluation rows are not in this snapshot.</p>
<img src="dpo-followup.png" alt="Real DPO loss, CPU fixed-pair control, and teacher/student score distribution">
<p><strong>Working diagnosis:</strong> this is a very short, restricted-adapter experiment whose teacher-only preference data are far above the student's sampled outputs. The measured transfer to new prompts is weak. An implementation failure in the actual trained checkpoint remains possible, but no sign/reference/gradient-wiring bug has been demonstrated. The available evidence does not establish one causal root cause.</p>
<table><tr><th>Question</th><th>New evidence</th><th>Interpretation</th></tr>
<tr><td>Can the production DPO code learn at its actual settings?</td><td>Random tiny diffusers UNet, rank8, FP32, β=5000, LR=1e−5, clip1, 250 repeated-pair updates: loss 0.6931 → 0.00039–0.00059 across three seeds. Reference and frozen weights stayed exactly unchanged.</td><td>The original test's LR was 1,000× larger, but the new check closes that wiring-test gap. It does not establish that SD1.5 can fit the real data.</td></tr>
<tr><td>Does the logged loss prove failed training-set fitting?</td><td>Exactly 1,000 distinct prompts, each visited once. The last 50 updates average loss 0.68584 and implicit accuracy 54.46%.</td><td>These are measurements on new prompts, before their updates. No fixed training panel was evaluated, so optimizer failure, poor transfer, and undertraining cannot be separated.</td></tr>
<tr><td>Do preferences address the student's current failures?</td><td>All 14,970 pairs compare two teacher images. On development data, teachers beat original students in 98.78% of comparisons; 97.14% of teacher images beat all four sampled original students. Mean teacher–student gap 3.39879.</td><td>Strong evidence of a quality-distribution mismatch. The data teach relative ranking among teachers, without directly constraining preference over current student outputs.</td></tr>
<tr><td>Is the preference labeling obviously broken?</td><td>Every stored winner agrees with its cached score. Mean within-teacher pair score gap 0.86146; 8.61% have gap below 0.1.</td><td>No reversed-label finding. Small-margin examples exist but are not the majority.</td></tr>
<tr><td>Does higher β make the optimizer unable to move?</td><td>β5000 learns the fixed example. β500 makes roughly twice the denoising change after 250 updates in the same tiny-model control, while its own loss remains higher.</td><td>β changes the scale and regularization of the target. Loss values across β are not comparable quality metrics. This control does not identify the best real-model β.</td></tr>
</table>
<h2>Why the synthetic DPO comparison was easier</h2>
<p>The synthetic preference sampler chooses uniformly across the shared content/style catalog, then adds noise and generates preference labels. The later campaign additionally broadens the support and training contexts. This covers the region used by both synthetic generators; it is not a teacher-only preference bank. The synthetic run also adapts all denoiser weights and uses 512,000 pair presentations at 8,000 updates. The image run adapts 1,594,368 attention-LoRA parameters and sees 14,970 pairs once (34.2× fewer presentations). These are material differences, not a controlled attribution of the result to any one of them.</p>
<p>The official Diffusion-DPO release trains the full UNet and documents 512-pixel SD1.5 training and a 2,000-update, batch-2,048 paper setup. Our rank8/256-pixel/250-update run is a small custom baseline, not a reproduction of that result. <a href="https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/README.md">Official settings</a>; <a href="https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py">official loss and optimizer</a>.</p>
<h2>Why teacher-only DPO need not close the teacher gap</h2>
<p>In exact categorical DPO, changing the total probability assigned to a disconnected group of compared outputs can leave all within-group log-probability ratios unchanged. The included counterexample keeps DPO loss fixed at 0.28768 while reducing teacher-output mass from 0.8 to 0.008 and mean reward from 20 to 16.04. Thus relative ranking alone need not improve sampling quality when the comparisons omit relevant outputs. This is a mathematical illustration of the data-coverage issue, not a claim that the diffusion-MSE surrogate is exactly a categorical likelihood or that this mechanism has been proved in our checkpoint.</p>
<p>The actual comparison graphs have a median 16 disconnected pairs/components per prompt. Shared model parameters can generalize between them, so disconnectedness is not by itself a bug. Connecting/resampling pairs and including student-generated outcomes are testable interventions.</p>
<h2>The next experiment should distinguish the causes</h2>
<ol>
<li><strong>Check the real adapters.</strong> Verify the exported step250 tensors against their published SHA256 receipts; compare training-state versus exported-adapter generations at fixed noise. Measure parameter and denoising changes. Evaluate adapter scales 0, 0.5 and 1 before using larger scales as an exploratory test.</li>
<li><strong>Run a real SD1.5 small-set fitting control.</strong> Repeatedly train on four training prompts and two real pairs per prompt at the existing settings. First fix VAE draws, timesteps and noise, then test fresh corruptions on the same images. Measure fixed-panel loss/margin before and after updates, trained-prompt image reward, and a separate development panel. Failure to fit fixed corruptions points to update/adapter issues; fitting without fresh-noise transfer points to corruption overfitting; successful preference fitting without image gains points toward sampling or preference coverage.</li>
<li><strong>Compare preference sources at a matched budget.</strong> Keep the existing teacher-only arm and add an arm with cached base/current-student images, scoring all images identically and retaining training prompts only. Mix teacher–student and student–student comparisons. Compare 4 prompts × about15 pairs with 32 prompts ×2 pairs per update at comparable pair processing counts; use fresh corruptions on revisits. Broader prompt batches are a hypothesis, not a measured improvement.</li>
<li><strong>Separate sampling quality from learning.</strong> Evaluate the same base/DPO checkpoints with the existing 256-pixel/10-step setup and 256-pixel/30-step setup; 512-pixel/30-step is an additional diagnostic. Always compare each adapter against its own same-setting baseline. Changing resolution/steps changes the experiment and is not a retroactive correction to the original score.</li>
<li><strong>Use DPO-specific tuning.</strong> Sweep β and LR only after the real fitting control passes, using fixed panels and development reward. The OT preservation-driven case for smaller steps does not establish the right DPO LR. All-step clipping does not, by itself, establish a tiny effective Adam step.</li>
</ol>
<h2>Verification and remaining inputs</h2>
<p>Nine new 250-update tiny-model controls completed, plus 12 existing mathematical, sampler-gradient, and export/reload tests passed. New analysis asserts exact prompt coverage, score/label agreement, logged DPO-margin consistency, and reconstructed score-gap consistency. All work used local CPU; no cloud resources were launched.</p>
<p class="limit">The public GitHub package contains checkpoint hashes, not the actual LoRA or optimizer tensors. The new 6.9GB dataset archive explicitly excludes those too. Each FP32 adapter has about 6.1MiB of tensors, so the two final adapters are the smallest useful handoff; training-state.pt is additionally needed to inspect optimizer history and exact training/export equivalence. No actual SD1.5 training was performed here. The CPU controls cannot rule out a stale, incorrectly exported or incorrectly evaluated production checkpoint.</p>
<p>Reproduce: <code>python dpo_signal_analysis.py</code>, <code>python dpo_cpu_control.py</code>, <code>python build_dpo_followup.py</code>. Dependencies: PyTorch, diffusers, peft, transformers, NumPy, Matplotlib; reviewed source snapshot at the recorded relative location. This follow-up does not modify historical results or production training code.</p>
</html>'''
(HERE/'dpo-followup.html').write_text(report)
print('Saved dpo-followup.html, dpo-followup.png, dpo-followup.pdf')
