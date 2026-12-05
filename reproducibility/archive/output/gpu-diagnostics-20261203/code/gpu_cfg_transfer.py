"""Isolate shared-LoRA unconditional-branch changes in CFG generation.

Fresh diagnostic adapters, four dev prompts and four paired seeds only.
This is not an audit of the unavailable production checkpoint.
"""
import json, os, time, types
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from gpu_fitting_control import PROMPTS, frozen_hash
OUT=Path('/opt/cs329h/results/cfg-transfer')
PREVIOUS=Path('/opt/cs329h/previous-results')

def save(name,data):
    p=OUT/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def conditional_only(self,latents,conditioning,timestep):
    # Both calls retain exactly the standard CFG UNet batch shape (2).
    inp=self.scheduler.scale_model_input(torch.cat([latents,latents]),timestep)
    with self.original():
        base=self.pipe.unet(inp,timestep,encoder_hidden_states=conditioning,return_dict=False)[0]
    adapted=self.pipe.unet(inp,timestep,encoder_hidden_states=conditioning,return_dict=False)[0]
    unconditional=base[:1];conditional=adapted[1:]
    return unconditional+self.cfg.student_guidance*(conditional-unconditional)

def conditional_only_scaled(self,latents,conditioning,timestep):
    # Divide the adapter's conditional contribution by guidance before CFG:
    # the final guided change is delta_cond rather than guidance*delta_cond.
    inp=self.scheduler.scale_model_input(torch.cat([latents,latents]),timestep)
    with self.original():
        base=self.pipe.unet(inp,timestep,encoder_hidden_states=conditioning,return_dict=False)[0]
    adapted=self.pipe.unet(inp,timestep,encoder_hidden_states=conditioning,return_dict=False)[0]
    base_guided=base[:1]+self.cfg.student_guidance*(base[1:]-base[:1])
    return base_guided+(adapted[1:]-base[1:])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(329);started=time.monotonic()
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.precision=='fp32', 'Control assumes production fp32 without autocast'
    with strict_numerics(True) as policy:
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        base_hash=frozen_hash(student);standard=student._predict
        conditions={pid:student.conditioning(PROMPTS[pid]) for pid in range(4,8)}
        texts={pid:reward.encode_text([PROMPTS[pid]]) for pid in range(4,8)}
        rows=[];baselines={};checks={}
        save('provenance.json',dict(scope=__doc__,source_commit='80b2f3a5ceda3650edf5d48f9d81fd6f994d1916',config=cfg.to_dict(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,numerics=policy,unconditional_intervention='Use base unconditional prediction, retaining adapted conditional prediction. Both UNet calls have batch size 2.',limits='Four dev prompts, one trained adapter per arm, no significance or production-quality claim. Guidance changes also alter baseline generation quality.'))
        def generate(arm,guidance,mode):
            cfg.student_guidance=guidance
            student._predict=standard if mode=='standard' else types.MethodType(conditional_only_scaled if mode=='conditional_only_scaled' else conditional_only,student)
            prior_file=PREVIOUS/f'{arm}-generated-scores.json'
            prior={(r['pid'],r['seed']):r['score'] for r in json.loads(prior_file.read_text())} if prior_file.exists() else {}
            discrepancies=[]
            with torch.no_grad():
                for pid in range(4,8):
                    for sample in range(4):
                        seed=800000+pid*100+sample;tick=time.monotonic()
                        image=student.sample(student.noise(seed),conditions[pid])
                        score=float(reward.score(reward.encode_images(image),texts[pid]))
                        row=dict(arm=arm,guidance=guidance,mode=mode,pid=pid,seed=seed,score=score,seconds=time.monotonic()-tick)
                        if arm=='base':baselines[guidance,pid,seed]=score
                        else:row['delta_vs_same_guidance_base']=score-baselines[guidance,pid,seed]
                        if mode=='standard' and guidance==7.5 and (pid,seed) in prior:
                            row['difference_vs_previous_run']=score-prior[pid,seed];discrepancies.append(abs(row['difference_vs_previous_run']))
                        rows.append(row);save('records.json',rows)
            selected=[r for r in rows if (r['arm'],r['guidance'],r['mode'])==(arm,guidance,mode)]
            summary=dict(arm=arm,guidance=guidance,mode=mode,images=len(selected),mean_score=sum(r['score'] for r in selected)/len(selected),seconds=time.monotonic()-started)
            if arm!='base':summary['mean_delta_vs_same_guidance_base']=sum(r['delta_vs_same_guidance_base'] for r in selected)/len(selected)
            if discrepancies:
                checks[arm]=dict(images=len(discrepancies),max_abs_score_difference=max(discrepancies),tolerance=1e-4,passed=max(discrepancies)<=1e-4)
                save('reproduction-checks.json',checks)
                assert checks[arm]['passed'], 'Historical standard-CFG score reproduction failed; investigate before interpreting intervention'
            print(json.dumps(summary),flush=True)
        # Zero-output adapter path matches historical base evaluation exactly.
        for guidance in [7.5,3.]:generate('base',guidance,'standard')
        for arm in ['fresh','fresh-lr1e-4']:
            student.pipe.unload_lora_weights();student.load_adapter(PREVIOUS/arm)
            for guidance in [7.5,3.]:
                for mode in ['standard','conditional_only']:generate(arm,guidance,mode)
        student.pipe.unload_lora_weights();student.load_adapter(PREVIOUS/'fresh')
        generate('fresh',7.5,'conditional_only_scaled')
        student._predict=standard
        assert frozen_hash(student)==base_hash, 'Frozen base weights changed'
        summaries=[]
        for arm in ['fresh','fresh-lr1e-4']:
            for guidance in [7.5,3.]:
                standard_rows={(r['pid'],r['seed']):r for r in rows if (r['arm'],r['guidance'],r['mode'])==(arm,guidance,'standard')}
                changed=[r for r in rows if (r['arm'],r['guidance'],r['mode'])==(arm,guidance,'conditional_only')]
                delta=[r['score']-standard_rows[r['pid'],r['seed']]['score'] for r in changed]
                per_prompt={pid:sum(r['score']-standard_rows[r['pid'],r['seed']]['score'] for r in changed if r['pid']==pid)/4 for pid in range(4,8)}
                summaries.append(dict(arm=arm,guidance=guidance,conditional_only_minus_standard_mean=sum(delta)/len(delta),win_fraction=sum(x>0 for x in delta)/len(delta),per_prompt_delta=per_prompt))
        std={(r['pid'],r['seed']):r for r in rows if (r['arm'],r['guidance'],r['mode'])==('fresh',7.5,'standard')}
        scaled=[r for r in rows if r['mode']=='conditional_only_scaled']
        delta=[r['score']-std[r['pid'],r['seed']]['score'] for r in scaled]
        summaries.append(dict(arm='fresh',guidance=7.5,mode='conditional_only_scaled',mean_delta_vs_standard=sum(delta)/len(delta),win_fraction=sum(x>0 for x in delta)/len(delta),per_prompt_delta={pid:sum(r['score']-std[r['pid'],r['seed']]['score'] for r in scaled if r['pid']==pid)/4 for pid in range(4,8)}))
        save('summary.json',dict(contrasts=summaries,caveat='Descriptive paired control, not evidence of reliable human-quality improvement. Conditional-only scaled makes guided update equal delta_cond; this is not exact norm matching to standard CFG, whose update combines conditional and unconditional vectors.'))
        save('complete.json',dict(images=len(rows),seconds=time.monotonic()-started,frozen_base_unchanged=True,reproduction_checks=checks))

if __name__=='__main__':main()
