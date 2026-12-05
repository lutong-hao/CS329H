"""Resumable joint large-head + late-layer SigLIP LoRA training on raw images."""
import argparse,json,math,signal,time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoProcessor
from attention_large import LargeAttentionReward,CONFIG as HEAD_CONFIG
from siglip_lora import install,adapter_state,CONFIG as LORA_CONFIG
from common import dataset,image,batches,save,predictions
from attention import REV
from prepare_large_attention import SIZES

def write(path,value):
    stage=path.with_suffix('.tmp');stage.write_text(json.dumps(value,indent=2)+'\n');stage.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    p.add_argument('--smoke',action='store_true');a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(32922)
    base=a.root/'large-attention-v1';data=base/'data';out=base/('smoke-results' if a.smoke else 'results');out.mkdir(exist_ok=True)
    if a.smoke:
        data=a.root/'overnight-data';splits,sha=dataset(data,(18000,1500,2000));splits={k:v[:n] for (k,v),n in zip(splits.items(),[4,4,4])}
    else:splits,sha=dataset(data,SIZES)
    model=AutoModel.from_pretrained(a.root/'model',local_files_only=True).eval().requires_grad_(False).bfloat16()
    adapter_info=install(model);head=LargeAttentionReward()
    processor=AutoProcessor.from_pretrained(a.root/'model',local_files_only=True,use_fast=False)
    lora=[p for p in model.parameters() if p.requires_grad]
    settings=dict(head=HEAD_CONFIG,lora=LORA_CONFIG,head_lr=8e-5,lora_lr=1e-5,epochs=4,
        microbatch=1,effective_batch=32,full_validation_pairs=len(splits['validation']),probe_pairs=min(256,len(splits['validation'])),
        full_validation_policy='At each completed epoch and at graceful session end; probe metrics never select the best checkpoint',
        checkpoint_every_steps=20,probe_every_steps=80,seed=32922)
    settings['warmup_steps']=50
    settings['evaluation_reserve']='At least four hours; calibrated from 32 validation pairs with 30% margin'
    optimizer=torch.optim.AdamW([
        dict(params=[p for p in head.parameters() if p.ndim>=2],lr=settings['head_lr'],weight_decay=.02,base_lr=settings['head_lr']),
        dict(params=[p for p in head.parameters() if p.ndim<2],lr=settings['head_lr'],weight_decay=0.,base_lr=settings['head_lr']),
        dict(params=lora,lr=settings['lora_lr'],weight_decay=0.,base_lr=settings['lora_lr'])])
    params=list(head.parameters())+lora;step=0;history=[];best=float('inf');best_step=None
    steps_epoch=math.ceil(len(splits['train'])/settings['effective_batch']);max_steps=steps_epoch*settings['epochs']
    if a.smoke:max_steps=2;settings['effective_batch']=2;steps_epoch=2
    provenance=dict(manifest=sha,revision=REV,settings=settings,adapter_info=adapter_info,
        head_parameters=sum(p.numel() for p in head.parameters()),total_trainable_parameters=sum(p.numel() for p in params),
        frozen_base_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        original_results_access='read-only; separate run directory',embeddings='Computed from raw images/prompts on every step; no stale final-feature cache')
    latest=out/'last.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        assert state['manifest']==sha and state['settings']==settings and state['revision']==REV
        head.load_state_dict(state['head']);missing,unexpected=model.load_state_dict(state['adapters'],strict=False)
        assert not unexpected and not any('lora_' in key for key in missing)
        optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng'])
        step,history,best,best_step=state['step'],state['history'],state['best'],state['best_step']
    write(out/'protocol.json',provenance)
    deadline=time.time()+900 if a.smoke else float((base/'deadline').read_text())
    train_until=deadline-(0 if a.smoke else 4*3600)
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def checkpoint(path,with_optimizer=True,metrics=None):
        state=dict(head=head.state_dict(),adapters=adapter_state(model),manifest=sha,revision=REV,settings=settings,
            step=step,history=history,best=best,best_step=best_step,metrics=metrics)
        if with_optimizer:state.update(optimizer=optimizer.state_dict(),rng=torch.get_rng_state())
        save(path,state)
    def logits(rows):
        prompts=[r['prompt'] for r in rows]*2;keys=[r['images'][j] for j in (0,1) for r in rows]
        text=processor(text=prompts,padding='max_length',truncation=True,max_length=64,return_attention_mask=True,return_tensors='pt')
        px=processor(images=[image(data,k) for k in keys],return_tensors='pt')['pixel_values'].bfloat16()
        with torch.autocast('cpu',dtype=torch.bfloat16):
            v=model.vision_model(pixel_values=px);t=model.text_model(input_ids=text['input_ids'])
            native=model.logit_scale.exp().float()*(F.normalize(v.pooler_output.float(),dim=-1)*F.normalize(t.pooler_output.float(),dim=-1)).sum(-1)
            scores=head(t.last_hidden_state,text['attention_mask'].bool(),v.last_hidden_state,native)
        left,right=scores.chunk(2)
        return left-right,torch.tensor([r['label'] for r in rows],dtype=torch.float32)
    @torch.inference_mode()
    def evaluate(rows,label):
        model.eval();head.eval();zs=[];ys=[]
        for i,group in enumerate(batches(rows,4)):
            if stopping or time.time()>deadline-180:raise TimeoutError('Preserve checkpoint before VM deadline')
            z,y=logits(group);zs.append(z);ys.append(y)
            if i%100==0:print('LARGE_EVAL_PROGRESS',label,min((i+1)*4,len(rows)),len(rows),flush=True)
        z,y=torch.cat(zs),torch.cat(ys)
        return dict(loss=float(F.binary_cross_entropy_with_logits(z,y)),accuracy=float(torch.where(z==0,.5,((z>0)==y).float()).mean()),pairs=len(rows)),z
    probe_gen=torch.Generator().manual_seed(32923)
    probe=[splits['validation'][i] for i in torch.randperm(len(splits['validation']),generator=probe_gen)[:settings['probe_pairs']].tolist()]
    write(out/'probe-membership.json',[r['pair_id'] for r in probe])
    started=time.monotonic();seen_this_session=0;last_full_step=None
    print('LARGE_LORA_START',json.dumps(provenance),flush=True)
    try:
        plan_path=out/'resource-plan.json'
        prior_plan=json.loads(plan_path.read_text()) if plan_path.exists() else None
        if not a.smoke and prior_plan and prior_plan['session_deadline_unix']==deadline:
            train_until=prior_plan['training_deadline_unix']
            print('LARGE_RESOURCE_PLAN_REUSED',json.dumps(prior_plan),flush=True)
        elif not a.smoke:
            tick=time.monotonic()
            evaluate(probe[:32],'evaluation-throughput-calibration')
            seconds_per_pair=(time.monotonic()-tick)/min(32,len(probe))
            reserve=max(4*3600,seconds_per_pair*(len(splits['validation'])+len(splits['test']))*1.3+600)
            train_until=deadline-reserve
            resource_plan=dict(evaluation_seconds_per_pair=seconds_per_pair,reserve_seconds=reserve,
                training_deadline_unix=train_until,session_deadline_unix=deadline)
            write(out/'resource-plan.json',resource_plan)
            print('LARGE_RESOURCE_PLAN',json.dumps(resource_plan),flush=True)
        while step<max_steps and not stopping and time.time()<train_until:
            epoch,offset=divmod(step,steps_epoch)
            generator=torch.Generator().manual_seed(32922+epoch)
            groups=torch.randperm(len(splits['train']),generator=generator).split(settings['effective_batch'])
            for group in groups[offset:]:
                if stopping or time.time()>=train_until:break
                model.train();head.train();optimizer.zero_grad(set_to_none=True)
                warmup=max(1,min(settings['warmup_steps'],max_steps//20));progress=max(0,(step-warmup)/max(1,max_steps-warmup))
                factor=min(1.,(step+1)/warmup)*(.1+.9*(1+math.cos(math.pi*progress))/2)
                for pg in optimizer.param_groups:pg['lr']=pg['base_lr']*factor
                total=0.;correct=0.;tick=time.monotonic()
                for idx in group.tolist():
                    z,y=logits([splits['train'][idx]]);loss=F.binary_cross_entropy_with_logits(z,y)
                    (loss/len(group)).backward();total+=float(loss.detach())
                    correct+=float(torch.where(z.detach()==0,.5,((z.detach()>0)==y).float()).sum())
                grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();step+=1;seen_this_session+=len(group)
                entry=dict(step=step,epoch=step/steps_epoch,train_loss=total/len(group),train_accuracy=correct/len(group),
                    train_pairs=len(group),train_accuracy_protocol='Online minibatch, pre-update, training mode; ties count as half correct',head_lr=optimizer.param_groups[0]['lr'],
                    lora_lr=optimizer.param_groups[-1]['lr'],gradient_norm=float(grad),step_seconds=time.monotonic()-tick,
                    training_pairs_seen_this_session=seen_this_session,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                with (out/'steps.jsonl').open('a') as stream:stream.write(json.dumps(entry)+'\n')
                write(out/'progress.json',entry);print('LARGE_LORA_STEP',json.dumps(entry),flush=True)
                if step%settings['checkpoint_every_steps']==0 or a.smoke:checkpoint(latest)
                if (step%settings['probe_every_steps']==0 or a.smoke) and time.time()<train_until:
                    metric,_=evaluate(probe,'validation-probe');entry['validation_probe']=metric;history.append(dict(entry));write(out/'curve.json',history)
                    print('LARGE_VALIDATION_PROBE',json.dumps(entry),flush=True);checkpoint(latest)
                if step%steps_epoch==0 and time.time()<train_until:
                    checkpoint(latest)
                    metric,z=evaluate(splits['validation'],'full-validation');entry['full_validation']=metric;last_full_step=step
                    if metric['loss']<best:
                        best=metric['loss'];best_step=step;checkpoint(out/'best.pt',False,metric)
                    history.append(dict(entry));write(out/'curve.json',history);checkpoint(latest)
                    predictions(out/f'validation-step-{step}.jsonl',splits['validation'],z,sha)
                if step>=max_steps:break
        checkpoint(latest)
        if not stopping and last_full_step!=step:
            metric,z=evaluate(splits['validation'],'full-validation-session-end');history.append(dict(step=step,full_validation=metric))
            if metric['loss']<best:
                best=metric['loss'];best_step=step;checkpoint(out/'best.pt',False,metric)
            write(out/'curve.json',history);predictions(out/f'validation-step-{step}.jsonl',splits['validation'],z,sha);checkpoint(latest)
        if not stopping and (out/'best.pt').exists():
            state=torch.load(out/'best.pt',map_location='cpu',weights_only=True);head.load_state_dict(state['head'])
            missing,unexpected=model.load_state_dict(state['adapters'],strict=False)
            assert not unexpected and not any('lora_' in k for k in missing)
            metric,z=evaluate(splits['test'],'fixed-test');predictions(out/'test.jsonl',splits['test'],z,sha)
            write(out/'test-report.json',dict(**metric,selected_step=best_step,manifest=sha))
    except TimeoutError as error:
        print('SESSION_TIME_LIMIT',str(error),flush=True)
    finally:
        # last.pt is saved at optimizer boundaries; do not overwrite it with a
        # selected best model paired with the latest optimizer state.
        write(out/'session-report.json',dict(status='training_complete' if step>=max_steps else 'paused_resumable',
            step=step,max_steps=max_steps,epoch=step/steps_epoch,training_pairs_seen_this_session=seen_this_session,
            best_validation_loss=best if math.isfinite(best) else None,best_step=best_step,
            seconds=time.monotonic()-started,checkpoint=str(latest)))
    print('LARGE_LORA_SESSION_FINISHED',step,max_steps,flush=True)

if __name__=='__main__':main()
