"""Untuned base-student resolution and DDIM-step quality control.

One frozen SD1.5 model with a freshly initialized, disabled adapter. Guidance
is 7.5 throughout. Four development prompts and four fixed seed identifiers
per prompt. Changing resolution changes latent tensor shape and trajectory;
same seed does not mean the same spatial noise or matched image content.
This diagnostic does not establish a model's native resolution or human quality.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from PIL import Image
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics, numerics_settings
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/baseline-quality')
CONDITIONS=[(256,10),(256,30),(512,10),(512,30)]

def save(name,data):
    t=OUT/(name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(OUT/name)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--previous-scores',type=Path,default=Path('/opt/cs329h/previous-results/base-generated-scores.json'));args=ap.parse_args()
    previous_rows=json.loads(args.previous_scores.read_text())
    previous={(r['pid'],r['seed']):r['score'] for r in previous_rows}
    expected={(pid,800000+pid*100+sample) for pid in range(4,8) for sample in range(4)}
    assert expected<=set(previous),'Historical baseline lacks one or more requested prompt/seed records'
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
    torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.precision=='fp32'
    cfg.student_resolution=256;cfg.student_steps=10;cfg.student_guidance=7.5
    started=time.monotonic();rows=[];summaries=[];phase='initialization'
    with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        base_hash=frozen_hash(student)
        adapter_initial=[p.detach().clone() for p in student.parameters()]
        conditions={pid:student.conditioning(PROMPTS[pid]) for pid in range(4,8)}
        texts={pid:reward.encode_text([PROMPTS[pid]]) for pid in range(4,8)}
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),conditions=[dict(resolution=r,ddim_steps=s) for r,s in CONDITIONS],
            prompt_ids=list(range(4,8)),prompts={pid:PROMPTS[pid] for pid in range(4,8)},seed_formula='800000+pid*100+sample, sample=0..3',
            guidance=7.5,adapter='Freshly initialized adapter disabled for every forward; no training',
            historical_scores_path=str(args.previous_scores),historical_scores_sha256=hashlib.sha256(args.previous_scores.read_bytes()).hexdigest(),
            historical_score_tolerance=1e-4,policy=policy,effective_numerics=numerics_settings(),
            torch=torch.__version__,gpu=torch.cuda.get_device_name(),base_sha256=base_hash,
            resolution_caveat='Resolution changes latent tensor shape. Seed identifiers are paired, but the spatial noise and trajectories are not the same across resolutions.',
            evaluation_caveat='Four reused development prompts and four seeds each. Descriptive model/pipeline diagnostic, not human-preference or population-level evidence.'))
        baselines={};reproduction=None
        try:
            with torch.no_grad(),student.original():
                for resolution,steps in CONDITIONS:
                    phase=f'{resolution}px-{steps}steps'
                    cfg.student_resolution=resolution;cfg.student_steps=steps
                    student.scheduler.set_timesteps(steps,device=student.device)
                    torch.cuda.reset_peak_memory_stats()
                    for pid in range(4,8):
                        for sample in range(4):
                            seed=800000+pid*100+sample;tick=time.monotonic()
                            noise=student.noise(seed)
                            image=student.sample(noise,conditions[pid],0,checkpointing=False)
                            score=float(reward.score(reward.encode_images(image,checkpointing=False),texts[pid]).mean())
                            path=f'images/base-r{resolution}-n{steps}-p{pid}-s{seed}.png'
                            pixels=(image[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
                            Image.fromarray(pixels).save(OUT/path)
                            row=dict(resolution=resolution,ddim_steps=steps,guidance=7.5,pid=pid,seed=seed,score=score,
                                latent_shape=list(noise.shape),image_path=path,seconds=time.monotonic()-tick)
                            if (resolution,steps)==(256,10):
                                baselines[pid,seed]=score;row['difference_vs_previous_run']=score-previous[pid,seed]
                            row['delta_vs_regenerated_256_10']=score-baselines[pid,seed]
                            rows.append(row);save('records.json',rows)
                    selected=[r for r in rows if (r['resolution'],r['ddim_steps'])==(resolution,steps)]
                    summary=dict(resolution=resolution,ddim_steps=steps,images=len(selected),mean_score=statistics.mean(r['score'] for r in selected),
                        mean_delta_vs_regenerated_256_10=statistics.mean(r['delta_vs_regenerated_256_10'] for r in selected),
                        win_fraction_vs_regenerated_256_10=statistics.mean(r['delta_vs_regenerated_256_10']>0 for r in selected),
                        mean_seconds_per_image=statistics.mean(r['seconds'] for r in selected),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                        per_prompt=[dict(pid=pid,mean_score=statistics.mean(r['score'] for r in selected if r['pid']==pid),
                            mean_delta=statistics.mean(r['delta_vs_regenerated_256_10'] for r in selected if r['pid']==pid)) for pid in range(4,8)])
                    summaries.append(summary);save('summary.json',dict(configurations=summaries,caveat=__doc__))
                    if (resolution,steps)==(256,10):
                        discrepancy=max(abs(r['difference_vs_previous_run']) for r in selected)
                        reproduction=dict(images=len(selected),max_abs_score_difference=discrepancy,tolerance=1e-4,passed=discrepancy<=1e-4)
                        save('reproduction-check.json',reproduction)
                        assert reproduction['passed'],'Historical baseline reproduction failed; inspect before attributing configuration differences'
                    print(json.dumps(dict(event='configuration_complete',**summary)),flush=True)
            assert frozen_hash(student)==base_hash,'Frozen base changed'
            assert all(torch.equal(p.detach(),o) for p,o in zip(student.parameters(),adapter_initial)),'Unused adapter changed'
            save('complete.json',dict(images=len(rows),configurations=len(CONDITIONS),seconds=time.monotonic()-started,
                frozen_base_unchanged=True,adapter_unchanged=True,strict_deterministic_errors=True,reproduction_check=reproduction))
        except BaseException as e:
            save('failure.json',dict(phase=phase,error=f'{type(e).__name__}: {e}',completed_images=len(rows)))
            raise

if __name__=='__main__':main()
