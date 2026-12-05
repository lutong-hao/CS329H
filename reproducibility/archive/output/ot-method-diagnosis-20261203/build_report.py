"""Build an OT-specific evidence report from saved measurements."""
from pathlib import Path
import base64
import gzip
import html
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/pickscore-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE/'original-ot-artifact-summary.json').read_text())
e = d['evaluation']; s = e['scalars']; lam = d['config']['preservation_weight']
source = HERE.parent/'gpu-diagnostics-20261203/code/results/dpo-final-2026-12-03/reference-ot-250-a6000/evaluation.jsonl.gz'
with gzip.open(source, 'rt') as f:
    rows = [json.loads(line) for line in f]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
ot = [s['original_transport']['mean'], s['adapted_transport']['mean']]
pres = [0, lam*s['preservation_squared']['mean']]
axes[0].bar(['Original student', 'OT250 adapter'], ot, label='Transport')
axes[0].bar(['Original student', 'OT250 adapter'], pres, bottom=ot, label='0.01 × preservation')
axes[0].set(title='Held-out objective nearly doubles', ylabel='Mean evaluated objective')
axes[0].legend(fontsize=8)
x = [r['original_transport'] for r in rows]
y = [r['adapted_transport']+lam*r['preservation_squared'] for r in rows]
axes[1].scatter(x,y,s=12,alpha=.6)
upper=max(max(x),max(y));axes[1].plot([0,upper],[0,upper],color='gray',linestyle='--')
axes[1].set(title='All 200 prompts worsen',xlabel='Original objective',ylabel='Adapted objective')
fig.suptitle('Original OT250 artifacts · 200 held-out prompts × four matched seeds',fontsize=12)
fig.savefig(HERE/'original-ot-objective.png',dpi=170);plt.close(fig)
def embed(name):
    return '<img alt="'+html.escape(name)+'" src="data:image/png;base64,'+base64.b64encode((HERE/name).read_bytes()).decode()+'">'
body = '<h1>Why is the OT method underperforming?</h1>'
body += '<p><b>The actual OT adapter fails its evaluated matching–preservation tradeoff.</b> The strongest current evidence points to poor realization of the desired feature movement through the trained generator. It does not establish a single causal bug.</p>'
body += f'<p>The original OT250 mean objective rises from <b>{e["combined_objective_original_mean"]:.6f} to {e["combined_objective_adapted_mean"]:.6f}</b>. Transport improves only {s["transport_improvement"]["mean"]:.6f}, while the weighted preservation cost is {pres[1]:.6f}, about {e["weighted_preservation_over_net_transport_improvement"]:.1f} times that improvement. Every held-out prompt worsens under this combined objective.</p>'
body += embed('original-ot-objective.png')
body += '<p>This evaluation uses four student images per prompt, whereas training used 17–32. The comparison uses matched original/adapted seeds and is evidence about the evaluated objective, not a measurement of each optimizer step. About 85% of drift is outside U, but that complement contains 95% of dimensions; that fraction alone is not proof of random or useless motion.</p>'
body += '<h2>What we checked directly</h2><ul><li>The production run already used four prompts/update, 17–32 images on each OT side, 64 balanced anchors, rank 64, and full ten-step gradients. The old two-image/teacher-only criticisms do not describe it.</li><li>The H/Hc construction, PSD root, quadratic cost and feature-gradient replay appear algebraically correct; 35 relevant CPU tests pass.</li><li>Hc is numerically rank 62–64 but effectively about rank 1.04. Approximately 99.30% of the OT value is mean matching, with 0.998 feature-gradient cosine to pure mean matching. Lower entropy does not substantially remove mean dominance in the saved-data sweep.</li><li>Saved generator endpoint motion is weakly aligned with the initial feature-space OT descent direction (mean cosine about 0.044). This is an endpoint statistic, not a parameter-gradient or optimizer-step measurement.</li><li>The reward geometry retains useful signal: OT improvement and reward improvement correlate strongly, and actual cached-feature controls can reduce OT while increasing nonlinear PickScore.</li></ul>'
body += '<h2>New feature-only controls</h2><p>In the original 200-prompt metric coordinates, aligning the student mean toward the teacher at the same metric-displacement budget gives mean OT improvement 0.00940 versus the actual endpoint improvement 0.00123. This is a relaxed counterfactual: it does not show that a shared LoRA can realize that movement or predict a new image reward. Default Sinkhorn translation-identity discrepancies reach 5.4e-5.</p>'
body += '<p>A separate real two-prompt, rank-4 smoke bank permits reconstruction of the nonlinear PickScore head. Feature-space OT optimization improves rewards by 0.397 and 4.401. Weak Hc directions inside U are almost unpenalized by matching and receive zero original preservation; finite perturbations can reduce nonlinear reward. Preserving the complement of the leading prompt-local direction improved one smoke endpoint by 0.256 and left the other essentially unchanged. These are off-manifold feature controls, not validated image-training fixes.</p>'
body += embed('smoke-feature-oracle.png')
body += '<h2>The decisive missing GPU test</h2><p>The preceding GPU batch isolated sampler gradients, direct PickScore optimization and DPO. It did not run a faithful OT ablation with the actual image counts and four-prompt aggregation. The existing controlled harness only accepts two/four student images and forces one prompt/update.</p><p>The next controlled OT probe should retain the actual ragged 17–32-image problems and four-prompt batch, compare preservation weights 0, 0.001 and 0.01 on identical prompts/noise, and record component parameter-gradient norms/angles, per-image VJP contributions, actual Adam displacement, and objective changes before/after that displacement. A local weak-direction preservation term should be a separately named ablation. The 512-pixel baseline improvement does not establish that any of these OT changes work.</p>'
body += '<h2>Scope and artifacts</h2><p>This follow-up used CPU analysis; no new GPU was launched. The original private feature archive was not found locally, so the 200-prompt controls reconstruct metric coordinates from recorded distances. The real nonlinear-head controls use the smaller historical smoke bank.</p><ul>'
for file in ['original-ot-artifact-summary.json','centroid-control.json','smoke-feature-findings.txt','smoke-feature-summary.json','smoke-weak-direction-control.json']:
    body += f'<li><a href="{file}">{file}</a></li>'
body += '</ul>'
doc = '<!doctype html><html><head><meta charset="utf-8"><title>OT-specific diagnosis</title><style>body{font:17px/1.6 system-ui;max-width:1080px;margin:40px auto;padding:0 24px;color:#19313d}h1,h2{line-height:1.2}img{width:100%;margin:18px 0}a{color:#007c91}li{margin:9px 0}</style></head><body>'+body+'</body></html>'
(HERE/'ot-method-report.html').write_text(doc)
print(HERE/'ot-method-report.html')
