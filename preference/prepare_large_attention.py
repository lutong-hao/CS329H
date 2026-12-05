"""Extend Pick-a-Pic without changing any existing split membership or files."""
import argparse,collections,json,os,random,re,subprocess,tempfile,unicodedata,urllib.request
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from prepare import REPO,REV,COLS,decoded_id,digest
from common import dataset

PARENT_SHA='ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'
SIZES=(60000,6000,2000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    a=p.parse_args();base=a.root/'overnight-data';out=a.root/'large-attention-v1/data'
    parent,sha=dataset(base,(18000,1500,2000));assert sha==PARENT_SHA
    out.mkdir(parents=True,exist_ok=True);images=out/'images';images.mkdir(exist_ok=True)
    if (out/'manifest.jsonl').exists():dataset(out,SIZES);return
    owners={};pairs=set();counts=collections.Counter();rows=[]
    def keys(row):return ['prompt/'+row['prompt_key']]+['uid/'+v for v in row['uids']]+['pixels/'+v for v in row['images']]
    def record(row):
        assert row['pair_id'] not in pairs
        assert all(owners.get(k,row['split'])==row['split'] for k in keys(row))
        for k in keys(row):owners[k]=row['split']
        pairs.add(row['pair_id']);counts[(row['split'],row['prompt_key'])]+=1;rows.append(row)
    for split in ['test','validation','train']:
        for row in parent[split]:
            record(row)
            for key in row['images']:
                dest=images/(key+'.jpg')
                if not dest.exists():dest.symlink_to((base/'images'/(key+'.jpg')).resolve())
    files=[s['rfilename'] for s in json.load(urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}'))['siblings']]
    for split,target in [('validation',6000),('train',60000)]:
        shards=sorted(f for f in files if re.fullmatch(rf'data/{split}-.*\.parquet',f));random.Random(f'329/{split}').shuffle(shards)
        if split=='validation':
            # If official validation cannot supply enough disjoint pairs, reserve
            # previously unused prompt/image groups before expanding training.
            extra=sorted(f for f in files if re.fullmatch(r'data/train-.*\.parquet',f))
            random.Random('329/validation-holdout').shuffle(extra)
            shards+=extra
        for shard in shards:
            total=sum(r['split']==split for r in rows)
            if total>=target:break
            suffix='_heldout_for_validation' if split=='validation' and shard.startswith('data/train-') else ''
            receipt=out/(Path(shard).stem+suffix+'.json')
            if receipt.exists():
                for row in json.loads(receipt.read_text()):record(row)
                continue
            selected=[];print('LARGE_FETCH',split,shard,total,target,flush=True)
            with tempfile.NamedTemporaryFile(dir=out,suffix='.parquet') as tmp:
                subprocess.run(['curl','-fLsS','--retry','5','--retry-all-errors','--max-time','600','-o',tmp.name,
                    f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{shard}'],check=True)
                for batch in pq.ParquetFile(tmp.name).iter_batches(batch_size=12,columns=COLS):
                    for raw in batch.to_pylist():
                        label=raw['label_0'],raw['label_1']
                        if not raw['has_label'] or label not in [(0,1),(1,0)]:continue
                        prompt=' '.join(unicodedata.normalize('NFKC',raw['caption'] or '').split());key=prompt.casefold()
                        uids=[raw[f'image_{i}_uid'] for i in range(2)]
                        if not key or not all(uids) or uids[0]==uids[1]:continue
                        if counts[(split,key)]>=(4 if split=='train' else 16):continue
                        prekeys=['prompt/'+key]+['uid/'+v for v in uids]
                        if any(owners.get(k,split)!=split for k in prekeys):continue
                        blobs=[raw['jpg_0'],raw['jpg_1']]
                        try:hashes=[decoded_id(blob) for blob in blobs]
                        except (OSError,ValueError,TypeError,Image.DecompressionBombError):continue
                        pair_id=digest('|'.join(sorted(hashes)).encode())
                        if hashes[0]==hashes[1] or pair_id in pairs or any(owners.get('pixels/'+h,split)!=split for h in hashes):continue
                        for h,blob in zip(hashes,blobs):
                            dest=images/(h+'.jpg')
                            if not dest.exists():
                                stage=dest.with_suffix('.tmp');stage.write_bytes(blob);stage.replace(dest)
                        row=dict(split=split,prompt=prompt,prompt_key=key,images=hashes,uids=uids,label=int(label[0]),
                                 generators=[raw['model_0'],raw['model_1']],pair_id=pair_id,shard=shard)
                        record(row);selected.append(row);total+=1
                        if total>=target:break
                    if total>=target:break
            stage=receipt.with_suffix('.tmp');stage.write_text(json.dumps(selected));stage.replace(receipt)
            print('LARGE_SELECTED',split,total,target,flush=True)
        if sum(r['split']==split for r in rows)!=target:raise RuntimeError(f'Insufficient disjoint {split} rows')
    manifest=out/'manifest.jsonl';stage=manifest.with_suffix('.tmp')
    stage.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));stage.replace(manifest)
    expanded,signature=dataset(out,SIZES)
    for split in parent:assert expanded[split][:len(parent[split])]==parent[split]
    report=dict(signature=signature,parent_manifest=sha,repo=REPO,revision=REV,
        splits={s:dict(pairs=len(rr),prompts=len({r['prompt_key'] for r in rr}),images=len({k for r in rr for k in r['images']})) for s,rr in expanded.items()},
        existing_membership_preserved=True,test_unchanged=True,disjointness=['normalized prompt','upstream UID','decoded pixels','unordered pair'],
        validation_pairs_reserved_from_upstream_train=sum(r['shard'].startswith('data/train-') for r in expanded['validation']),
        validation_selection='Official validation first; if exhausted, reserve disjoint previously unused upstream-train groups before selecting new training rows')
    (out/'audit.json').write_text(json.dumps(report,indent=2));print('LARGE_DATA_READY',json.dumps(report),flush=True)

if __name__=='__main__':main()
