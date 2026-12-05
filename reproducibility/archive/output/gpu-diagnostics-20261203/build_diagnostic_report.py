import base64,html,json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent;R=P/'collected/results'
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def table(headers,rows):
 return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
def fmt(x):return 'pending' if x is None else f'{x:.4g}'
ledger=read(P/'budget-ledger.json',{})
grad=read(P/'gradient-summary.json',{}).get('probes',[])
body='<h1>GPU diagnostics: measured results</h1><p>December 3, 2026 · NVIDIA L4 · Google Cloud europe-west4-b · fresh rank-8 SD1.5 adapter, FP32.</p>'
body+='<p><b>Scope:</b> These controls use fresh adapters and newly generated, PickScore-labeled student images. They do not audit the unavailable trained checkpoint or reproduce the original SDXL teacher bank.</p>'
body+='<h2>Compute</h2><p>One g2-standard-4 Spot VM, 150 GB disposable disk, IAP-only SSH, no service account, verified three-hour automatic deletion. Estimated VM + disk + IP rate: $0.47078/hour; three-hour ceiling: $1.42, excluding transfer and tax. Overall authorized budget: $25.</p>'
body+='<p>Status: '+html.escape(ledger.get('status','unknown'))+'.</p>'
if ledger.get('estimated_vm_disk_ip_cost_usd') is not None:body+='<p>Estimated VM, disk and IP cost for this successful allocation: $'+fmt(ledger['estimated_vm_disk_ip_cost_usd'])+'. Billing has not been reconciled.</p>'
body+='<h2>Gradient horizon</h2><p>The 20-probe sweep held the forward image fixed while varying the number of differentiated denoising steps. All gradients were finite and frozen base weights remained unchanged. Full-trajectory LoRA gradient norms ranged from 757 to 5,754; two-step norms ranged from 1.01 to 8.30. Short-horizon directions were nearly orthogonal to the full gradient in these four samples. These are measured directional sensitivities, not Jacobian operator norms or a proof that full-horizon updates are better.</p>'
body+='<p>The two-step checkpointed and ordinary gradients differed by 9.1×10⁻⁶ in relative L2 norm. The measured denoising input/output adjoint ratio was 104–445 over the full trajectory. Random unit feature cotangents also produced large parameter gradients, so the effect is not explained solely by PickScore head scaling.</p>'
plot=P/'measured-gradient-controls.png'
if plot.exists():body+='<img alt="Measured gradient horizon and beta controls" src="data:image/png;base64,'+base64.b64encode(plot.read_bytes()).decode()+'">'
fine=read(R/'gradient-probe-fine-difference/records.json',[])
if fine:
 rows=[]
 for r in fine:
  for x in r.get('finite_difference',{}).get('records',[]):rows.append([r['gradient_steps'],fmt(x['epsilon']),fmt(x['analytic_directional_derivative']),fmt(x['central_difference']),fmt(x['relative_error'])])
 body+='<h2>Finite differences at smaller perturbations</h2><p>The detached prefix is held fixed for each check. Large perturbations of 10⁻³ to 10⁻² did not match the full-trajectory local derivative; the following finer sweep tests local agreement and rounding effects.</p>'+table(['Gradient steps','Perturbation L2','Analytic derivative','Central difference','Relative error'],rows)
body+='<p><b>Finite-difference conclusion:</b> The two-step derivative agrees to about 0.15% at perturbation 3×10⁻⁵. For the ten-step derivative, the best relative error in the finer FP32 sweep remains about 43%. Its large computed gradient is therefore not quantitatively validated by this finite-difference experiment. This may involve floating-point sensitivity, nonlinearity, or a gradient-path problem; these controls do not resolve that distinction.</p>'
beta=read(R/'beta-gradient-scale-control.json',{}).get('records',[])
if beta:body+='<h2>DPO scale control</h2><p>At zero-output initialization, beta scaled raw gradient magnitude 100× across the sweep, while clipped Adam update norms stayed almost identical. This is a first-update control; beta can still affect subsequent learning and saturation.</p>'+table(['Beta','Raw gradient norm','Adam update L2'],[[r['beta'],fmt(r['raw_gradient_norm']),fmt(r['adam_displacement_l2'])] for r in beta])
fit=read(P/'fitting-summary.json',{}).get('arms',{})
if fit:
 rows=[]
 for arm,a in fit.items():
  h=a.get('heldout_corruption',{});g=a.get('paired_generation',{})
  rows.append([arm,a.get('train',{}).get('steps',0),fmt(a.get('train',{}).get('last',{}).get('loss')),fmt(h.get('train_prompts',{}).get('mean_loss')),fmt(h.get('dev_prompts',{}).get('mean_loss')),fmt(g.get('train_prompts',{}).get('mean_delta')),fmt(g.get('dev_prompts',{}).get('mean_delta'))])
 body+='<h2>DPO fitting and transfer</h2><p>Each arm starts from identical initialization: four training prompts, four development prompts, two pairs per prompt, eight pairs per optimizer update, beta=5000, gradient clipping=1, AdamW without weight decay. Fixed/fresh use learning rate 10⁻⁵; the third arm uses 10⁻⁴. Held-out corruption evaluation uses eight stratified draws per pair. Generation compares four new matched seeds per prompt. Initial DPO loss is 0.693.</p>'+table(['Arm','Updates','Last training loss','Held-out noise: train loss','Held-out noise: dev loss','Generation Δ: train','Generation Δ: dev'],rows)
 body+='<p><b>Interpretation limit:</b> Four development prompts and one adapter per arm are too few to establish a reliable quality improvement or select a production learning rate. Training loss with changing corruptions is not directly comparable to repeated fixed-corruption training loss. Matched held-out evaluations are the appropriate comparison.</p>'
roundtrip=read(R/'roundtrip.json')
if roundtrip:body+='<p>Exported adapter save/load round trip: '+html.escape(str(roundtrip))+'.</p>'
guide=read(R/'guidance-control/records.json',[])
if guide:
 rows=[]
 for steps in [10,30]:
  for g in [1.01,3.,7.5]:
   rs=[r for r in guide if r['steps']==steps and r['guidance']==g]
   if rs:rows.append([steps,g,len(rs),fmt(statistics.mean(r['gradient']['l2'] for r in rs)),fmt(min(r['gradient']['l2'] for r in rs)),fmt(max(r['gradient']['l2'] for r in rs))])
 body+='<h2>Guidance and discretization</h2><p>Full-trajectory derivatives for one prompt and two seeds. Guidance and step-count changes also change the forward images; this probes sensitivity, not generation quality.</p>'+table(['DDIM steps','Guidance','Seeds','Mean gradient norm','Minimum','Maximum'],rows)
body+='<h2>What to change next</h2><ul><li>For pathwise OT, validate the complete sampler derivative before treating full-horizon gradients as reliable. The short-prefix check passes, while the full check remains unresolved. Keep the same perturbation, prefix, precision and forward path in follow-up comparisons.</li><li>Test lower guidance as a stability intervention with matched quality evaluation. Guidance=3 reduced gradient norms in both tested seeds. Simply increasing to 30 DDIM steps did not fix the amplification and sometimes worsened it substantially.</li><li>Retain fresh corruption draws and evaluate new prompts and new generation seeds. Do not raise learning rate solely to reduce training loss: the 10×-higher-rate arm overfit this control bank.</li><li>Track actual optimizer displacement and clipped gradients alongside raw norms. Changing beta alone need not reduce the initial clipped Adam update.</li><li>Before selecting production settings, use more held-out prompts and training replicas. These four-prompt development results are a fitting diagnostic, not a quality benchmark.</li></ul>'
body+='<h2>Other providers</h2><p>Prices checked December 3, 2026. Alternative-provider stock was not authenticated or reserved; posted prices do not guarantee availability.</p>'+table(['Provider','GPU','VRAM','Listed compute/hour','3-hour compute'],[['RunPod','A40','48 GB','$0.59','$1.77'],['RunPod','RTX A6000','48 GB','$0.69','$2.07'],['RunPod','L40S','48 GB','$1.09','$3.27'],['Lambda','A6000','48 GB','$1.09','$3.27'],['Vast.ai','Marketplace offers','varies','quote-dependent','quote-dependent']])
body+='<p>Sources: <a href="https://www.runpod.io/pricing">RunPod pricing</a>, <a href="https://docs.runpod.io/pods/pricing">RunPod storage/billing</a>, <a href="https://lambda.com/pricing">Lambda pricing</a>, <a href="https://vast.ai/pricing">Vast.ai marketplace pricing</a>. Applicable storage and taxes are extra. With the GCP GPU acquired, no other-provider purchase was needed.</p>'
(P/'diagnostic-report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>GPU diagnostic results</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#152533;max-width:1200px;margin:40px auto;padding:0 24px}h1,h2{line-height:1.2}h2{margin-top:36px}table{width:100%;border-collapse:collapse;font-size:14px;margin:18px 0}th,td{padding:10px;text-align:left;border-bottom:1px solid #dbe3e8}th{background:#edf4f6}img{max-width:100%}a{color:#086b80}</style></head><body>'+body+'</body></html>')
