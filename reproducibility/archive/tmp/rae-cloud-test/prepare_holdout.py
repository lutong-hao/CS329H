"""Select and materialize a shared Pick-a-Pic holdout with checkpoint split audits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import tempfile
import unicodedata

from PIL import Image, ImageOps
import pyarrow.parquet as pq
import requests

ROOT = Path('/opt/siglip-attention')
ARCHIVES = {
    '18k': (ROOT/'overnight-data/manifest.jsonl', 'ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'),
    '60k': (ROOT/'large-attention-v1/data/manifest.jsonl', '498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'),
    '360k': (Path('/mnt/pickapic360k/run/data/manifest.jsonl'), 'e83906145b67a801e5f1b76532c92f3baebca376c301138026d090ef543e4e42'),
}
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
DATASET = 'liuhuohuo2/pick-a-pic-v2'
SEED = 3291205
TARGET = 800


def normal(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def decoded_jpeg(blob):
    if isinstance(blob, dict):
        blob=blob['bytes']
    with Image.open(io.BytesIO(blob)) as image:
        rgb=ImageOps.exif_transpose(image).convert('RGB')
    return blob, sha_bytes(str(rgb.size).encode()+rgb.tobytes())


def chosen_images(source, candidates):
    """Read only the two JPEG columns in row groups containing selected rows."""
    endpoint=f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{source}'
    filecols=('jpg_0','jpg_1')
    with requests.Session() as session, tempfile.TemporaryFile(dir='.') as sparse:
        with session.head(endpoint, allow_redirects=False, timeout=30) as reply:
            reply.raise_for_status()
            size=int(reply.headers.get('x-linked-size') or reply.headers['content-length'])
            url=reply.headers.get('location',endpoint)

        def verify(response, first, last):
            if response.status_code!=206 or response.headers.get('content-range')!=f'bytes {first}-{last-1}/{size}':
                raise ValueError(f'Invalid response for a Parquet range: HTTP {response.status_code}')

        end=max(0,size-65536)
        with session.get(url,headers={'Range':f'bytes={end}-{size-1}'},timeout=30) as response:
            verify(response,end,size)
            footer=response.content
        assert footer[-4:]==b'PAR1'
        needed=size-8-int.from_bytes(footer[-8:-4],'little')
        if needed<end:
            with session.get(url,headers={'Range':f'bytes={needed}-{end-1}'},timeout=30) as response:
                verify(response,needed,end)
                footer=response.content+footer
            end=needed
        sparse.seek(end)
        sparse.write(footer)
        sparse.flush()
        metadata=pq.ParquetFile(sparse).metadata
        starts=[0]
        groups={}
        for i in range(metadata.num_row_groups):
            group=metadata.row_group(i)
            starts.append(starts[-1]+group.num_rows)
            records=[row for row in candidates if starts[-2]<=row['row_idx']<starts[-1]]
            if not records:
                continue
            groups[i]=records
            chunks=[group.column(j) for j in range(group.num_columns) if group.column(j).path_in_schema in filecols]
            assert len(chunks)==2
            sizes=[(chunk.dictionary_page_offset or chunk.data_page_offset,chunk.total_compressed_size) for chunk in chunks]
            left=min(first for first,n in sizes)
            right=max(first+n for first,n in sizes)
            for attempt in range(3):
                try:
                    with session.get(url,headers={'Range':f'bytes={left}-{right-1}'},stream=True,timeout=(12,60)) as response:
                        verify(response,left,right)
                        sparse.seek(left)
                        amount=0
                        for block in response.iter_content(1024*1024):
                            sparse.write(block)
                            amount+=len(block)
                        assert amount==right-left
                    break
                except (OSError,ValueError,AssertionError):
                    if attempt==2:
                        raise
        sparse.flush()
        reader=pq.ParquetFile(sparse)
        records=[]
        for i,group in groups.items():
            table=reader.read_row_group(i,columns=filecols)
            for record in group:
                local=record['row_idx']-starts[i]
                try:
                    a,b=[decoded_jpeg(table[name][local].as_py()) for name in filecols]
                except (OSError,TypeError,ValueError):
                    continue
                item=dict(record,hash_a=a[1],hash_b=b[1])
                for slot,(blob,checksum) in zip(('a','b'),(a,b)):
                    path=Path('images')/(checksum+'.jpg')
                    if not path.exists():
                        with tempfile.NamedTemporaryFile(dir='images',delete=False) as f:
                            f.write(blob)
                            temp=Path(f.name)
                        temp.replace(path)
                    item['path_'+slot]=str(path)
                records.append(item)
        return records


def main():
    out=Path('holdout')
    out.mkdir(exist_ok=True)
    if (out/'manifest.jsonl').exists() and (out/'images.tar').exists():
        print('Existing holdout manifest and image archive',flush=True)
        return
    out_images=Path('images')
    out_images.mkdir(exist_ok=True)
    excluded_prompts=set()
    excluded_uids=set()
    excluded_pixels=set()
    for _,(path,expected) in ARCHIVES.items():
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                row=json.loads(line)
                excluded_prompts.add(normal(row['prompt']))
                excluded_uids.update(row['uids'])
                excluded_pixels.update(row['images'])
        assert digest.hexdigest()==expected
    distinct=defaultdict(list)
    with gzip.open('holdout-candidates.jsonl.gz','rt') as stream:
        for row in map(json.loads,stream):
            if row['prompt_key'] not in excluded_prompts and row['image_0_uid'] not in excluded_uids and row['image_1_uid'] not in excluded_uids:
                distinct[row['prompt_key']].append(row)
    rng=random.Random(SEED)
    prompts=sorted(distinct)
    rng.shuffle(prompts)
    ordered=[]
    seen_uid=set()
    for key in prompts:
        choices=sorted(distinct[key],key=lambda row:(row['source_file'],row['row_idx']))
        rng.shuffle(choices)
        for row in choices:
            uids={row['image_0_uid'],row['image_1_uid']}
            if len(uids)==2 and not (uids & seen_uid):
                row['priority']=len(ordered)
                ordered.append(row)
                seen_uid.update(uids)
                break
    print('DISJOINT_CANDIDATES',len(ordered),'PROMPTS',len(prompts),flush=True)
    assert len(ordered)>=TARGET
    chosen=ordered[:min(len(ordered),TARGET+140)]
    groups=defaultdict(list)
    for row in chosen:
        groups[row['source_file']].append(row)
    materialized=[]
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs=pool.map(lambda group:chosen_images(*group),sorted(groups.items()))
        for n,records in enumerate(jobs,1):
            materialized.extend(records)
            if n%5==0 or n==len(groups):
                print('IMAGE_SHARDS',n,len(groups),'ROWS',len(materialized),flush=True)
    used_pixels=set()
    selected=[]
    rejected=0
    for rec in sorted(materialized,key=lambda x:x['priority']):
        pixels={rec['hash_a'],rec['hash_b']}
        if len(pixels)!=2 or pixels&excluded_pixels or pixels&used_pixels:
            rejected+=1
            continue
        used_pixels.update(pixels)
        selected.append(rec)
        if len(selected)==TARGET:
            break
    assert len(selected)==TARGET, f'Only {len(selected)} retained pairs'
    assert len({row['ranking_id'] for row in selected})==TARGET
    assert len({row['prompt_key'] for row in selected})==TARGET
    assert len(used_pixels)==2*TARGET
    stage=out/'manifest.tmp'
    stage.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected))
    stage.replace(out/'manifest.jsonl')
    audit=dict(seed=SEED,dataset=DATASET,revision=REVISION,rows=TARGET,distinct_prompts=TARGET,
               distinct_pixel_hashes=len(used_pixels),cloud_manifests={k:v[1] for k,v in ARCHIVES.items()},
               excluded_all_cloud_split_membership_by=['normalized prompt','image UID','decoded RGB hash'],
               excluded_rae_and_public_evaluation_by=['normalized prompt','image UID'],
               retained_after_metadata_exclusion=len(ordered),candidates_materialized=len(materialized),rejected_pixels=rejected,
               manifest_sha256=sha_bytes((out/'manifest.jsonl').read_bytes()))
    (out/'selection.json').write_text(json.dumps(audit,indent=2)+'\n')
    with tarfile.open(out/'images.tmp','w') as archive:
        for path in sorted({row[k] for row in selected for k in ('path_a','path_b')}):
            archive.add(path,arcname=path)
    (out/'images.tmp').replace(out/'images.tar')
    print('HOLDOUT_READY',json.dumps(audit),flush=True)


if __name__=='__main__':
    main()
