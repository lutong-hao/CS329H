"""Reproduce the read-only preprocessing audit and matched SigLIP controls.

The original run performed these same operations as separate SSH audit scripts.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from transformers import CLIPProcessor
    from frozen_sweep_common import FrozenCache,REVISION
    from semantic_statistics import unit
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    model=a.root/'pretrained-geometry/models/pickscore'
    processor=CLIPProcessor.from_pretrained(model,local_files_only=True,use_fast=False)
    prompts=sorted({r['prompt'] for r in rows})
    sizes=dict(zip(prompts,map(len,processor.tokenizer(prompts,truncation=False,padding=False)['input_ids'])))
    flags=[i for i,row in enumerate(rows) if sizes[row['prompt']]>77]
    preprocessing=dict(max_tokens=77,unique_validation_prompts=len(prompts),
        unique_prompts_truncated=sum(n>77 for n in sizes.values()),validation_pairs_with_truncated_prompt=len(flags),
        maximum_untruncated_tokens=max(sizes.values()),truncated_pair_indices=flags,
        processor=json.loads((model/'preprocessor_config.json').read_text()))
    (a.out/'preprocessing.json').write_text(json.dumps(preprocessing,indent=2)+'\n')
    cache=FrozenCache(a.root);cache.validate_coverage(rows)
    z=[unit(cache.take('image_pooled',[r['images'][s] for r in rows]).numpy()) for s in (0,1)]
    diff=z[0]-z[1];old=np.load(a.run/'image-scores.npz');axes=np.load(a.run/'siglip-text.npz')['axes']
    error=float(abs(diff@axes.T-(old['semantic'][:,0]-old['semantic'][:,1])).max())
    assert error<1e-7
    np.savez_compressed(a.out/'siglip-image-differences.npz',differences=diff.astype(np.float32),
        pair_ids=np.array([r['pair_id'] for r in rows]),revision=np.array(REVISION),reconstruction_error=np.array(error))
    print('Prepared truncation flags and identical SigLIP random-control inputs.')


if __name__=='__main__':main()
