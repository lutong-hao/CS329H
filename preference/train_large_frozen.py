"""Train a large transformer on frozen SigLIP tokens, optionally with expanded data."""
import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attention_large import LargeAttentionReward, CONFIG
from common import dataset, save, predictions

REV = 'dd658faac399427308559e2c3ac1e99cbe43845d'
SIGNATURE = 'ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


class Cache:
    def __init__(self, root):
        info = json.loads((root / 'index.json').read_text())
        assert info['manifest'] == SIGNATURE and info['revision'] == REV
        self.arrays = {k: np.load(root / (k + '.npy'), mmap_mode='r') for k in
                       ('image', 'text', 'mask', 'image_pooled', 'text_pooled', 'image_done', 'text_done')}
        assert self.arrays['image_done'].all() and self.arrays['text_done'].all()
        self.text = {k: i for i, k in enumerate(info['texts'])}
        self.image = {k: i for i, k in enumerate(info['images'])}
        self.scale = json.loads((root / 'scale.json').read_text())['native_scale']

    def batch(self, rows):
        ti = [self.text[r['prompt']] for r in rows] * 2
        vi = [self.image[r['images'][side]] for side in (0, 1) for r in rows]
        def take(name, ix):
            return torch.from_numpy(np.array(self.arrays[name][ix], copy=True)).float()
        native = self.scale * (take('text_pooled', ti) * take('image_pooled', vi)).sum(-1)
        return take('text', ti), take('mask', ti).bool(), take('image', vi), native


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--train-threads',type=int,default=2)
    p.add_argument('--extract-threads',type=int,default=4)
    p.add_argument('--expanded',action='store_true',help='Use prepared 60k/6k/2k data with a separate layered feature cache')
    p.add_argument('--init-checkpoint',type=Path,help='Warm-start head weights only; new optimizer for expanded data')
    a = p.parse_args()
    if a.expanded and not a.init_checkpoint:p.error('--expanded requires an explicit frozen-head initialization checkpoint')
    assert a.train_threads>0 and a.extract_threads>0
    torch.set_num_threads(a.train_threads)
    torch.manual_seed(329)
    a.out.mkdir(parents=True, exist_ok=True)
    source=a.root/('large-attention-v1/data' if a.expanded else 'overnight-data')
    splits, sha = dataset(source,(60000,6000,2000) if a.expanded else (18000,1500,2000))
    if a.expanded:
        assert sha=='498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'
        parent,parent_sha=dataset(a.root/'overnight-data',(18000,1500,2000))
        assert parent_sha==SIGNATURE
        assert all(splits[k][:len(v)]==v for k,v in parent.items())
    else:assert sha == SIGNATURE
    if a.smoke:
        if a.expanded:
            splits=dict(train=splits['train'][18000:18064],validation=splits['validation'][1500:1508],test=splits['test'][:8])
        else:splits = {k: v[:n] for (k,v),n in zip(splits.items(), (64,8,8))}
    if a.expanded:
        from large_attention_cache import LayeredCache
        write(a.out/'data-plan.json',dict(manifest=sha,revision=REV,
            sizes={k:len(v) for k,v in splits.items()},
            unique_images={k:len({im for row in v for im in row['images']}) for k,v in splits.items()},
            initialization=str(a.init_checkpoint),head_parameters=55770626,
            encoder='frozen; loaded only during feature extraction',
            deadline=a.deadline,epochs=1,batch=32,learning_rate=5e-5))
        cache=LayeredCache(a.root,sum(splits.values(),[]),sha,extra=a.out.parent/('smoke-cache' if a.smoke else 'cache'),data=source)
        write(a.out/'phase.json',dict(phase='extracting_frozen_features',manifest=sha,cache=cache.progress()))
        torch.set_num_threads(a.extract_threads)
        try:cache.ensure(sum(splits.values(),[]),deadline=a.deadline)
        except TimeoutError as error:
            write(a.out/'session-report.json',dict(status='feature_extraction_paused_resumable',reason=str(error),cache=cache.progress()))
            return
        cache.release_encoder();torch.set_num_threads(a.train_threads);torch.manual_seed(329)
    else:cache = Cache(a.root / 'attention-cache')
    head = LargeAttentionReward()
    init_sha=None
    if a.init_checkpoint:
        import hashlib
        init_sha=hashlib.sha256(a.init_checkpoint.read_bytes()).hexdigest()
        initial=torch.load(a.init_checkpoint,map_location='cpu',weights_only=True)
        assert initial['manifest']==SIGNATURE and initial['revision']==REV and initial['settings']['config']==CONFIG and initial['settings']['frozen_encoder']
        head.load_state_dict(initial['head']);del initial
    settings = dict(config=CONFIG, seed=329, epochs=1 if a.smoke or a.expanded else 3,
        effective_batch=32, microbatch=2, lr=5e-5 if a.expanded else 8e-5, warmup=1 if a.smoke else 50,
        weight_decay=.02, eval_every=200 if a.expanded else 100, checkpoint_every=20,
        frozen_encoder=True, cache_read_only=True, train_pairs=len(splits['train']),
        validation_pairs=len(splits['validation']), test_pairs=len(splits['test']),
        selection=('lowest full expanded 6000-pair validation BCE; test once at session end' if a.expanded else 'lowest full original 1500-pair validation BCE; test once at session end'),
        comparison=('expanded Pick-a-Pic training and validation; original test unchanged; no longer a matched-data capacity comparison' if a.expanded else 'same train/validation/test membership and 3 passes as original small-head selected checkpoint; different head, batch size and LR'),
        initialization=(f'head weights from {a.init_checkpoint}; fresh optimizer; source SHA256 {init_sha}' if a.init_checkpoint else 'fresh, not the memorized diagnostic or joint-LoRA checkpoint'))
    protocol = dict(settings=settings, manifest=sha, revision=REV,
        train_threads=a.train_threads,extract_threads=a.extract_threads,
        trainable_parameters=sum(p.numel() for p in head.parameters()),
        encoder_loaded=False, original_results='read-only; separate output directory')
    assert protocol['trainable_parameters'] == 55770626
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in head.parameters() if p.ndim>=2],weight_decay=.02),
        dict(params=[p for p in head.parameters() if p.ndim<2],weight_decay=0.)],lr=settings['lr'])
    step, best, best_step, history = 0, float('inf'), None, []
    steps_epoch = math.ceil(len(splits['train']) / settings['effective_batch'])
    max_steps = steps_epoch * settings['epochs']
    latest = a.out / 'last.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        assert state['manifest']==sha and state['revision']==REV and state['settings']==settings
        head.load_state_dict(state['head']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        step,best,best_step,history = [state[k] for k in ('step','best','best_step','history')]
    write(a.out/'protocol.json', protocol)
    write(a.out/'phase.json',dict(phase='training',manifest=sha))
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def checkpoint(path, metrics=None, full=True):
        d = dict(head=head.state_dict(),manifest=sha,revision=REV,settings=settings,
                 step=step,best=best,best_step=best_step,history=history,metrics=metrics)
        if full:d.update(optimizer=optimizer.state_dict(),rng=torch.get_rng_state())
        save(path,d)
    def logits(rows):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            scores = head(*cache.batch(rows)[:4])
        left,right = scores.chunk(2)
        return left-right,torch.tensor([r['label'] for r in rows],dtype=torch.float32)
    @torch.inference_mode()
    def evaluate(rows, label):
        head.eval(); zs=[]; ys=[]; tick=time.monotonic()
        for i in range(0,len(rows),4):
            if stopping or time.time()>a.deadline-60:raise TimeoutError('Evaluation interrupted safely')
            z,y=logits(rows[i:i+4]);zs.append(z);ys.append(y)
        z,y=torch.cat(zs),torch.cat(ys)
        assert torch.isfinite(z).all()
        metric=dict(loss=float(F.binary_cross_entropy_with_logits(z,y)),
            accuracy=float(torch.where(z==0,.5,((z>0)==y).float()).mean()),
            pairs=len(rows),seconds=time.monotonic()-tick)
        print('FROZEN_EVAL',label,json.dumps(metric),flush=True)
        return metric,z
    if a.smoke:
        head.eval()
        with torch.no_grad():
            rows=splits['train'][:2]; z,_=logits(rows)
            swapped=[dict(r,images=list(reversed(r['images']))) for r in rows]
            inverse,_=logits(swapped)
            assert torch.allclose(z,-inverse,atol=.025,rtol=.025), (z,inverse)
            text,mask,visual,native=cache.batch(rows)[:4]
            with torch.autocast('cpu',dtype=torch.bfloat16):
                base=head(text,mask,visual,native)
                perturbed=text.clone();perturbed[~mask]=100
                masked=head(perturbed,mask,visual,native)
                altered=head(text.flip(0),mask.flip(0),visual,native)
                altered_image=head(text,mask,visual.flip(0),native)
            assert torch.allclose(base,masked,atol=.025,rtol=.025), 'Padding affects reward'
            assert not torch.allclose(base,altered,atol=1e-7,rtol=0), 'Prompt has no effect'
            assert not torch.allclose(base,altered_image,atol=1e-7,rtol=0), 'Image has no effect'
        write(a.out/'functional-checks.json',dict(pair_swap=True,padding_invariance=True,
            prompt_sensitivity=True,image_sensitivity=True,encoder_loaded=False))
    started=time.monotonic(); train_until=a.deadline-1800
    last_eval=None
    try:
        if a.expanded and not a.smoke and step==0 and not history:
            metric,z=evaluate(splits['validation'],'initial-expanded-validation')
            best,best_step,last_eval=metric['loss'],0,0
            history.append(dict(step=0,validation=metric,initialization=True))
            write(a.out/'curve.json',history)
            checkpoint(a.out/'best.pt',metric,False)
            predictions(a.out/'best-validation.jsonl',splits['validation'],z,sha)
            checkpoint(latest)
        while step<max_steps and not stopping and time.time()<train_until:
            epoch,offset=divmod(step,steps_epoch)
            gen=torch.Generator().manual_seed(329+epoch)
            groups=torch.randperm(len(splits['train']),generator=gen).split(settings['effective_batch'])
            for group in groups[offset:]:
                if stopping or time.time()>=train_until:break
                head.train();optimizer.zero_grad(set_to_none=True); tick=time.monotonic();total=0.;correct=0.
                progress=max(0,(step-settings['warmup'])/max(1,max_steps-settings['warmup']))
                lr=settings['lr']*min(1.,(step+1)/settings['warmup'])*(.1+.9*(1+math.cos(math.pi*progress))/2)
                for pg in optimizer.param_groups:pg['lr']=lr
                for ix in group.split(settings['microbatch']):
                    z,y=logits([splits['train'][i] for i in ix.tolist()])
                    loss=F.binary_cross_entropy_with_logits(z,y)
                    (loss*len(ix)/len(group)).backward();total+=float(loss.detach())*len(ix)
                    correct+=float(torch.where(z.detach()==0,.5,((z.detach()>0)==y).float()).sum())
                grad=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True))
                if a.smoke:assert any(p.grad is not None and bool(p.grad.count_nonzero()) for p in head.blocks[0].text_to_image.parameters())
                optimizer.step();step+=1
                entry=dict(step=step,epoch=step/steps_epoch,train_loss=total/len(group),
                    train_accuracy=correct/len(group),train_pairs=len(group),lr=lr,
                    gradient_norm=grad,step_seconds=time.monotonic()-tick,
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                with (a.out/'steps.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
                write(a.out/'progress.json',entry);print('FROZEN_STEP',json.dumps(entry),flush=True)
                if step%settings['checkpoint_every']==0 or a.smoke:checkpoint(latest)
                if step%settings['eval_every']==0 or step%steps_epoch==0 or a.smoke:
                    checkpoint(latest)
                    metric,z=evaluate(splits['validation'],'full-validation');last_eval=step
                    entry['validation']=metric;history.append(dict(entry));write(a.out/'curve.json',history)
                    if metric['loss']<best:
                        best,best_step=metric['loss'],step;checkpoint(a.out/'best.pt',metric,False)
                        predictions(a.out/'best-validation.jsonl',splits['validation'],z,sha)
                    checkpoint(latest)
                if step>=max_steps:break
        checkpoint(latest)
        if not stopping and last_eval!=step:
            metric,z=evaluate(splits['validation'],'session-end-validation')
            history.append(dict(step=step,validation=metric));write(a.out/'curve.json',history)
            if metric['loss']<best:
                best,best_step=metric['loss'],step;checkpoint(a.out/'best.pt',metric,False)
                predictions(a.out/'best-validation.jsonl',splits['validation'],z,sha)
            checkpoint(latest)
        if not stopping and (not a.expanded or step>=max_steps) and (a.out/'best.pt').exists():
            state=torch.load(a.out/'best.pt',map_location='cpu',weights_only=True);head.load_state_dict(state['head'])
            metric,z=evaluate(splits['test'],'fixed-test')
            predictions(a.out/'test.jsonl',splits['test'],z,sha)
            write(a.out/'test-report.json',dict(**metric,selected_step=best_step,manifest=sha,
                old_small_head_test_accuracy=.6495,accuracy_difference_pp=100*(metric['accuracy']-.6495)))
    except TimeoutError as error:
        print('FROZEN_INTERRUPTED',str(error),flush=True)
    finally:
        write(a.out/'session-report.json',dict(status='training_complete' if step>=max_steps else 'paused_resumable',
            step=step,max_steps=max_steps,epoch=step/steps_epoch,best_step=best_step,
            best_validation_loss=best if math.isfinite(best) else None,seconds=time.monotonic()-started))
    if a.smoke:
        restored=torch.load(latest,map_location='cpu',weights_only=True)
        head.load_state_dict(restored['head']);optimizer.load_state_dict(restored['optimizer'])
        assert restored['step']==2 and len(restored['optimizer']['state'])>0
        (a.out/'success').touch()
    print('FROZEN_FINISHED',step,max_steps,flush=True)


if __name__=='__main__':main()
