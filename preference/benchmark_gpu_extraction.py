"""Bounded real-image SigLIP2 patch-token extraction benchmark; no training."""
import gc, io, json, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

ROOT=Path('/opt/siglip-gpu-benchmark'); ROOT.mkdir(exist_ok=True)
REPO='liuhuohuo2/pick-a-pic-v2'; DATA_REV='f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
MODEL='google/siglip2-so400m-patch16-384'; REV='dd658faac399427308559e2c3ac1e99cbe43845d'
assert torch.cuda.is_available()
torch.set_num_threads(2)
report=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,model=MODEL,revision=REV,
            images=512,comparison_target=200000,existing_comparisons=60000,
            added_comparisons=140000,max_new_images=280000,measurements=[])
def persist():
    (ROOT/'report.json').write_text(json.dumps(report,indent=2))
    print('GPU_BENCH_REPORT '+json.dumps(report),flush=True)
start=time.monotonic()
samples=json.loads((ROOT/'sample.json').read_text())
blobs=[(ROOT/r['image']).read_bytes() for r in samples]
captions=[r['prompt'] for r in samples]
report.update(sample_source='512 seeded random unique training images from existing Pick-a-Pic cache',dataset_download_measured=False)
assert len(blobs)==512
report['sample_jpeg_bytes']=sum(map(len,blobs))
tick=time.monotonic()
processor=AutoProcessor.from_pretrained(ROOT/"model",local_files_only=True,use_fast=False)
model=AutoModel.from_pretrained(ROOT/"model",local_files_only=True,torch_dtype=torch.bfloat16).eval().requires_grad_(False).to('cuda')
report['model_load_seconds']=time.monotonic()-tick

def decode(bb):
    result=[]
    for blob in bb:
        with Image.open(io.BytesIO(blob)) as im: result.append(ImageOps.exif_transpose(im).convert('RGB'))
    return result

@torch.inference_mode()
def image_batch(bb):
    inp=processor(images=decode(bb),return_tensors='pt')
    out=model.vision_model(pixel_values=inp['pixel_values'].to('cuda',dtype=torch.bfloat16))
    assert out.last_hidden_state.shape[1:]==(576,1152)
    assert torch.isfinite(out.last_hidden_state).all()
    return out.last_hidden_state.float().half().cpu().numpy(),F.normalize(out.pooler_output.float(),dim=-1).half().cpu().numpy()

for bs in (8,16,32):
    try:
        image_batch(blobs[:bs]); torch.cuda.synchronize()
        for repeat in range(2):
            tokens=np.lib.format.open_memmap(ROOT/'image-tokens.npy',mode='w+',dtype=np.float16,shape=(512,576,1152))
            pooled=np.lib.format.open_memmap(ROOT/'image-pooled.npy',mode='w+',dtype=np.float16,shape=(512,1152))
            torch.cuda.reset_peak_memory_stats(); tick=time.monotonic()
            for i in range(0,512,bs):
                z,p=image_batch(blobs[i:i+bs]);tokens[i:i+len(z)]=z;pooled[i:i+len(z)]=p
                tokens.flush();pooled.flush()
            torch.cuda.synchronize(); seconds=time.monotonic()-tick
            report['measurements'].append(dict(kind='image',batch=bs,repeat=repeat,seconds=seconds,items=512,items_per_second=512/seconds,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30))
            del tokens,pooled;persist()
    except torch.cuda.OutOfMemoryError:
        report['measurements'].append(dict(kind='image',batch=bs,error='cuda_oom'))
        gc.collect();torch.cuda.empty_cache();persist()
texts=list(dict.fromkeys(captions))
with torch.inference_mode():
    tick=time.monotonic()
    for i in range(0,len(texts),32):
        inp=processor(text=texts[i:i+32],padding='max_length',truncation=True,max_length=64,return_attention_mask=True,return_tensors='pt')
        out=model.text_model(input_ids=inp['input_ids'].to('cuda'))
        assert torch.isfinite(out.last_hidden_state).all()
        np.save(ROOT/'text-batch.npy',out.last_hidden_state.float().half().cpu().numpy())
        np.save(ROOT/'text-pooled.npy',F.normalize(out.pooler_output.float(),dim=-1).half().cpu().numpy())
        np.save(ROOT/'text-mask.npy',inp['attention_mask'].numpy())
    torch.cuda.synchronize()
    report['text']=dict(items=len(texts),seconds=time.monotonic()-tick)
report['complete']=True;persist()
print('GPU_EXTRACTION_BENCHMARK_COMPLETE',flush=True)
