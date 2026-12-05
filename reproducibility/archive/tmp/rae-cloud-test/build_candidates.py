"""Draw candidate pairs from unused Pick-a-Pic v2 shards by metadata only."""
import gzip
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pandas as pd

WORKSPACE = Path.cwd()
CACHE_SOURCE = WORKSPACE / 'tmp/rae-data-replay/source'
sys.path.insert(0, str(CACHE_SOURCE))
import replay
from spot.data import pickapic

SEED = 3291205
DATASET = 'liuhuohuo2/pick-a-pic-v2'
OUT = WORKSPACE / 'tmp/rae-cloud-test'
SOURCE_MANIFEST = WORKSPACE / 'output/preference/rae-training-set-replay/pairs.parquet'


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value or '').split()).casefold()


def main():
    replay.cache.mkdir(exist_ok=True, parents=True)
    files = pickapic.list_split_files(DATASET)
    order = np.random.default_rng(0).permutation(len(files['train']))
    source_shards = {files['train'][i] for i in order[:128]}
    pool = sorted(set(files['train']) - source_shards)
    indices = np.random.default_rng(SEED).permutation(len(pool))[:128]
    selected = [pool[i] for i in indices]
    original = pd.read_parquet(SOURCE_MANIFEST, columns=['prompt','uid_a','uid_b'])
    excluded = set(original['prompt'].map(norm))
    excluded_images = set(original['uid_a']) | set(original['uid_b'])
    for split in ('validation','test','validation_unique','test_unique'):
        for path in files[split]:
            before = pd.read_parquet(replay.cache / Path(path).name,
                                     columns=['caption','image_0_uid','image_1_uid'])
            excluded.update(before['caption'].fillna('').map(norm))
            excluded_images.update(before['image_0_uid'])
            excluded_images.update(before['image_1_uid'])
    stage=OUT/'holdout-candidates.tmp'
    kept=0
    prompts=set()
    with gzip.open(stage,'wt') as stream:
        for start in range(0,len(selected),12):
            batch=selected[start:start+12]
            raw=pickapic.read_metadata(DATASET,batch,workers=12)
            prepared,_=pickapic.clean_pairs(raw,drop_ties=True)
            fields=['ranking_id','caption','image_0_uid','image_1_uid','model_0','model_1','label','source_file','row_idx']
            for row in prepared[fields].to_dict('records'):
                key=norm(row['caption'])
                if key in excluded or row['image_0_uid'] in excluded_images or row['image_1_uid'] in excluded_images:
                    continue
                prompts.add(key)
                row['prompt_key']=key
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                kept+=1
            print('CANDIDATE_SCAN',min(start+len(batch),len(selected)),kept,len(prompts),flush=True)
    stage.replace(OUT/'holdout-candidates.jsonl.gz')
    (OUT/'candidate-provenance.json').write_text(json.dumps(dict(seed=SEED,dataset=DATASET,revision=replay.REV,source_shards=selected,
        pairs=kept,unique_prompts=len(prompts),excluded_rae_and_public_evaluation_prompt_count=len(excluded)),indent=2)+'\n')


if __name__ == '__main__':
    main()
