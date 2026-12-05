"""Fresh-adapter gradient sensitivity to guidance and DDIM discretization."""
import json, os, time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.probe import GradientTrace, vector_statistics
from gpu_fitting_control import PROMPTS, frozen_hash
OUT=Path('/opt/cs329h/results/guidance-control')
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(329); torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    with strict_numerics(True):
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();base=frozen_hash(student);rows=[]
        condition=student.conditioning(PROMPTS[0]);text=reward.encode_text([PROMPTS[0]])
        for steps in [10,30]:
            cfg.student_steps=steps;student.scheduler.set_timesteps(steps,device=student.device)
            for guidance in [1.01,3.,7.5]:
                cfg.student_guidance=guidance
                for seed in [329,330]:
                    started=time.monotonic();trace=GradientTrace();trace.sample(seed)
                    image=student.sample(student.noise(seed),condition,steps,trace=trace)
                    features=reward.encode_images(image,trace=trace)
                    loss=-reward.score(features,text).mean()
                    trace.begin('negative_reward',1.)
                    raw=torch.autograd.grad(loss,params+trace.leaves,allow_unused=True)[:len(params)]
                    trace.end()
                    grads=[torch.zeros_like(p,device='cpu') if g is None else g.detach().cpu() for p,g in zip(params,raw)]
                    assert all(torch.isfinite(g).all() for g in grads)
                    row=dict(steps=steps,guidance=guidance,seed=seed,score=-float(loss.detach()),gradient=vector_statistics(grads),stages=trace.records,seconds=time.monotonic()-started)
                    rows.append(row);(OUT/'records.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
                    print(json.dumps({k:v for k,v in row.items() if k!='stages'}),flush=True)
                    trace.release();del image,features,loss,raw,grads
        assert frozen_hash(student)==base
        (OUT/'complete.json').write_text(json.dumps(dict(probes=len(rows),base_unchanged=True,caveat='Guidance and step changes also change the sampled image; this is a sensitivity diagnostic, not a quality comparison.'))+'\n')
if __name__=='__main__':main()
