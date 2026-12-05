"""Fresh SD1.5 gradient-chain diagnostic; does not recreate trained checkpoints."""
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.probe import GradientTrace, vector_statistics, finite_difference_check
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/gradient-probe-fine-difference')

def save(name,data):
    p=OUT/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(329)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    started=time.monotonic()
    with strict_numerics(True) as numerics:
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters()
        names=[n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]
        base_hash=frozen_hash(student)
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),numerics=numerics,
             gpu=torch.cuda.get_device_name(),torch=torch.__version__,base_sha256=base_hash,
             caveat='Stage adjoint ratios are directional sensitivities, not Jacobian operator norms. Unit cotangents separate head scale from generator amplification.'))
        records=[]
        for pid in range(1):
            condition=student.conditioning(PROMPTS[pid]);text=reward.encode_text([PROMPTS[pid]])
            for seed in [329]:
                noise=student.noise(seed);gradients={};reference_features=None
                for steps in [2,10]:
                    tick=time.monotonic();trace=GradientTrace();trace.sample(seed)
                    prefix=student.freeze_prefix(noise,condition,steps)
                    image=student.sample(noise,condition,steps,prefix=prefix,trace=trace)
                    features=reward.encode_images(image,trace=trace)
                    detached=features.detach().requires_grad_(True)
                    negative_reward=-reward.score(detached,text).mean()
                    cotangent=torch.autograd.grad(negative_reward,detached)[0].detach()
                    random=torch.randn(cotangent.shape,generator=torch.Generator().manual_seed(771)).to(cotangent)
                    random=random/random.norm()
                    components={};head_norm=float(cotangent.norm())
                    for index,(name,vector) in enumerate([('negative_reward',cotangent),('random_unit',random)]):
                        trace.begin(name,1.)
                        raw=torch.autograd.grad((features*vector).sum(),params+trace.leaves,
                            retain_graph=index==0,allow_unused=True)[:len(params)]
                        trace.end()
                        values=[torch.zeros_like(p,device='cpu') if g is None else g.detach().cpu() for p,g in zip(params,raw)]
                        assert all(torch.isfinite(v).all() for v in values), 'Non-finite parameter gradient'
                        components[name]=vector_statistics(values)
                        if name=='negative_reward':
                            gradients[steps]=values
                            components[name]['parameter_norm_per_unit_feature_cotangent']=components[name]['l2']/max(head_norm,1e-30)
                            components[name]['largest_modules']=sorted([
                                dict(name=n,l2=float(v.double().norm())) for n,v in zip(names,values)],key=lambda r:r['l2'],reverse=True)[:12]
                        del raw
                    cpu_features=features.detach().cpu()
                    if reference_features is None:reference_features=cpu_features
                    feature_difference=float((cpu_features-reference_features).abs().max())
                    assert feature_difference<1e-5, 'Changing gradient suffix changed forward features'
                    row=dict(prompt_id=pid,prompt=PROMPTS[pid],seed=seed,gradient_steps=steps,
                        negative_reward=float(negative_reward.detach()),reward_feature_gradient_l2=head_norm,
                        forward_feature_max_difference=feature_difference,components=components,
                        stages=trace.records,seconds=time.monotonic()-tick,
                        peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
                    trace.release();del features,image,detached,negative_reward
                    if pid==0 and seed==329 and steps in [2,10]:
                        def loss():
                            x=student.sample(noise,condition,steps,prefix=prefix)
                            return -reward.score(reward.encode_images(x),text).mean()
                        row['finite_difference']=finite_difference_check(params,gradients[steps],loss,gradients[steps],[1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4])
                    if pid==0 and seed==329 and steps==2:
                        x=student.sample(noise,condition,steps,prefix=prefix,checkpointing=False)
                        f=reward.encode_images(x,checkpointing=False)
                        loss=-reward.score(f,text).mean()
                        raw=torch.autograd.grad(loss,params,allow_unused=True)
                        actual=[torch.zeros_like(p,device='cpu') if g is None else g.detach().cpu() for p,g in zip(params,raw)]
                        diff=vector_statistics([a-b for a,b in zip(actual,gradients[steps])])['l2']
                        row['checkpointing_comparison']=dict(relative_gradient_error=diff/max(vector_statistics(gradients[steps])['l2'],1e-30),feature_max_abs=float((f.detach().cpu()-cpu_features).abs().max()))
                        del x,f,loss,raw,actual
                    records.append(row);save('records.json',records)
                    print(json.dumps({k:v for k,v in row.items() if k not in ['stages','finite_difference']}),flush=True)
                full=gradients[10];fullnorm=vector_statistics(full)['l2']
                for row in records:
                    if row['prompt_id']==pid and row['seed']==seed:
                        g=gradients[row['gradient_steps']];norm=vector_statistics(g)['l2']
                        dot=sum(float((a.double()*b.double()).sum()) for a,b in zip(g,full))
                        row['gradient_cosine_to_full']=dot/max(norm*fullnorm,1e-30)
                        row['gradient_norm_relative_to_full']=norm/max(fullnorm,1e-30)
                save('records.json',records)
        assert frozen_hash(student)==base_hash,'Frozen base changed'
        save('complete.json',dict(seconds=time.monotonic()-started,probes=len(records),base_unchanged=True))

if __name__=='__main__':main()
