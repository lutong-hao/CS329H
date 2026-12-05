"""Reproducible planning arithmetic; no cloud calls and no measured L4 claim."""
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'review-training-20261203-v2/results/public1k-debug-2026-12-03'
training_path = next(SOURCE.glob('*dpo*/train.jsonl'))
rows = [json.loads(s) for s in training_path.read_text().splitlines()][10:]
seconds = sum(r['step_seconds'] for r in rows)
pairs = sum(r['pairs_processed'] for r in rows)
measured_pair_seconds = seconds/pairs

# These transfer factors and image-generation rates are hypotheses to replace
# with a warm-cache L4 benchmark. They are NOT benchmark measurements.
pair_seconds = [measured_pair_seconds*f for f in (1.5,4.0)]
image_seconds = [3.,10.]  # 256px DDIM10 generation + scoring + ordinary overhead.
disk = 150*0.000136986
rates = {
    'T4 + n1-standard-4': dict(vm=4*.031611+15*.004237+.35, ipv4=.005),
    'L4 g2-standard-4 on demand': dict(vm=.706832276, ipv4=.005),
    'L4 g2-standard-8 on demand': dict(vm=.853624312, ipv4=.005),
    'L4 g2-standard-8 Spot': dict(vm=.510832, ipv4=.0025),
    'A100 40GB a2-highgpu-1g on demand': dict(vm=3.673385, ipv4=.005),
}
for item in rates.values():
    item['disk_150GiB_pd_balanced']=disk
    item['total_hourly_excluding_transfer']=item['vm']+disk+item['ipv4']

def hours(n_pairs=0, n_images=0, other=(0.,0.)):
    return [n_pairs*pair_seconds[i]/3600+n_images*image_seconds[i]/3600+other[i] for i in range(2)]

stages = [
    dict(name='Setup and benchmark', hours=[.5,1.],
         work='Stage pinned models, selected inputs and weights; time DPO pair, generated image, and tiny OT update; check memory.'),
    dict(name='Existing checkpoint and fixed-panel checks',hours=[.15,.4],
         work='Hash/tensor and training/export roundtrip checks; original/DPO/OT at same seeds; fixed preference evaluation with several corruptions; small 10-vs30-step subset.'),
    dict(name='Real-model fitting control',hours=hours(n_pairs=1024,n_images=64,other=(.05,.12)),
         work='Four train prompts, two pairs each, 64 updates per arm; identical initialization; fixed-corruption and fresh-corruption arms (1,024 pair presentations total). Score train-prompt generations and fresh corruptions.'),
    dict(name='OT and direct-reward direction checks',hours=[.5,1.5],
         work='Four train prompts, four fresh students per prompt; reuse all cached teachers and geometry. Three arms: OT+preservation, OT only, direct reward. Eight updates per arm with one prompt/update; component gradients and measured Adam displacement. Exact timing depends on probe overhead.'),
    dict(name='Preference-source comparison',hours=hours(n_pairs=3200,n_images=512),
         work='64 train prompts, eight cached original-student images each. Two fresh adapters, 100 updates each, eight prompts x two pairs/update. Teacher-only versus equal mix of teacher-teacher, teacher-student and student-student pairs. Label every pair by actual scores; never label by source. Same optimizer, prompt schedule and corruption policy. Retain cached student RGB.'),
    dict(name='Paired development screening',hours=hours(n_images=384),
         work='32 development prompts x four identical seeds x base/two new arms. Prompt-bootstrap paired reward differences; retain individual outputs, preference margins, diversity and visual contact sheets.'),
]
hourly=rates['L4 g2-standard-8 on demand']['total_hourly_excluding_transfer']
for s in stages:
    s['on_demand_usd_range']=[h*hourly for h in s['hours']]
total_hours=[sum(s['hours'][i] for s in stages) for i in range(2)]

result=dict(date='2026-12-03',currency='USD',region='us-central1',status='proposal_not_launched',
    rates=rates,sources={
        'GPU_and_G2_VM':'https://cloud.google.com/products/compute/pricing/accelerator-optimized',
        'N1_CPU_RAM':'https://cloud.google.com/products/compute/resources/pricing',
        'disk':'https://cloud.google.com/compute/disks-image-pricing',
        'IP':'https://cloud.google.com/vpc/network-pricing',
        'runtime_limit':'https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime'},
    measured_baseline=dict(gpu='NVIDIA RTX A6000',updates=len(rows),pairs=pairs,
        update_seconds=seconds,seconds_per_pair=measured_pair_seconds,
        note='Steps11–250; first ten were on H200 NVL and excluded. Original completed OT run used H200 NVL. Old L4 smoke used BF16 and a different workload, so it is not a production timing calibration.'),
    unmeasured_assumptions=dict(L4_to_A6000_pair_time_multiplier=[1.5,4.0],
        L4_seconds_per_DPO_pair=pair_seconds,L4_seconds_per_generated_scored_image=image_seconds,
        precision='FP32 for initial diagnostics; changing precision is a separate validated experiment.',
        caveat='Runtime intervals are planning assumptions, not confidence intervals or guaranteed completion times.'),
    stages=stages,estimated_total_hours=total_hours,
    estimated_on_demand_execution_usd=[h*hourly for h in total_hours],
    proposed_limit=dict(max_elapsed_gpu_hours=8,vm_disk_ip_usd_at_limit=8*hourly,
        transfer_storage_and_contingency_reserve_usd=2,total_incremental_planned_ceiling_usd=8*hourly+2,
        behavior='One VM at a time, global cumulative spend includes any restarts. Save checkpoints/results outside auto-deleting VM before termination. Stop after failed control, defer optional stages when remaining estimate exceeds allowance. Provisioning retries must not create simultaneous VMs.',
        caveat='A time cap bounds this VM runtime, not unrelated account charges; prices, exports, taxes and retained resources require accounting. Budget alerts are not the stopping mechanism.'),
    implementation_needed=['A controlled DPO runner with fixed/repeated panels and sampled pairs per prompt; current bank-cover production loop processes every stored pair for each sampled prompt.',
        'Cache student RGB, VAE posterior statistics, labels and frozen reference predictions for fixed diagnostic corruptions.',
        'Use corrected variable-teacher diagnostic selection; current source validator has the previously identified ragged-bank mismatch.'],
    not_in_first_budget=['Full H/Hc re-estimation or new SDXL generations','Large beta x LR x rank sweep','Definitive statistical test of a +0.014 effect','A final untouched test after development choices'],
    statistical_scope=dict(screening_prompts=32,seeds_per_prompt=4,
        approximate_standard_error_using_old_OT_variance=math.sqrt(.03871250683115477/(32*4)),
        caveat='Old OT variance does not establish DPO or arm-difference variance; use this only to explain why the small panel screens large failures rather than confirming tiny gains. Compare arms using per-prompt paired differences.'))
assert len(rows)==240
assert result['proposed_limit']['total_incremental_planned_ceiling_usd']<10
assert stages[2]['hours'][0]<stages[2]['hours'][1]
(HERE/'diagnostic-budget.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ('rates','estimated_total_hours','estimated_on_demand_execution_usd','proposed_limit','statistical_scope')},indent=2))
