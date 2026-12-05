"""Summarize measured stage adjoints without labeling raw scale as explosion."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
path=HERE/'collected/results/gradient-probe/records.json'
rows=json.loads(path.read_text())
summary=[]
for row in rows:
    stages={r['stage']:r for r in row['stages']}
    def norm(name):
        return stages.get(name,{}).get('gradients',{}).get('negative_reward',{}).get('l2')
    def ratio(left,right):
        a,b=norm(left),norm(right)
        return a/b if a is not None and b is not None and b>0 else None
    fd=row.get('finite_difference',{}).get('records',[])
    summary.append(dict(prompt_id=row['prompt_id'],seed=row['seed'],steps=row['gradient_steps'],
        reward_parameter_gradient=row['components']['negative_reward']['l2'],
        reward_parameter_norm_per_unit_feature_cotangent=row['components']['negative_reward']['parameter_norm_per_unit_feature_cotangent'],
        random_unit_parameter_gradient=row['components']['random_unit']['l2'],
        gradient_cosine_to_full=row.get('gradient_cosine_to_full'),
        gradient_norm_relative_to_full=row.get('gradient_norm_relative_to_full'),
        image_adjoint=norm('image/output'),feature_adjoint=norm('pickscore/features'),
        vae_input_adjoint=norm('vae/input'),vae_output_adjoint=norm('vae/output'),
        prefix_adjoint=norm('denoise/%02d/input'%(10-row['gradient_steps'])),
        directional_vae_adjoint_ratio=ratio('vae/input','vae/output'),
        directional_denoising_adjoint_ratio=ratio('denoise/%02d/input'%(10-row['gradient_steps']),'denoise/09/output'),
        checkpointing=row.get('checkpointing_comparison'),
        finite_difference_relative_errors={str(r['epsilon']):r['relative_error'] for r in fd},
        seconds=row['seconds'],peak_gpu_gb=row['peak_gpu_gb']))
result=dict(scope='Fresh zero-output rank-8 SD1.5 LoRA at production precision and sampler settings; negative PickScore objective and random-unit feature VJP controls.',
    limits='Norm ratios describe the measured direction, not operator norms. Longer horizons add parameter contributions as well as propagating adjoints. Finite differences can be affected by activation kinks and float32 rounding. No trained checkpoint or original teacher bank is used.',
    probes=summary)
(HERE/'gradient-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
