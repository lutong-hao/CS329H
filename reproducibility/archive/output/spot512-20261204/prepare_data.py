"""Download hash-verified cached teachers, never generate teachers.
Selection is text-reviewed, then deterministic within that eligible pool.
Original scientific train/heldout memberships are preserved. No score selection.
"""
import base64,concurrent.futures,gzip,hashlib,importlib.util,json,random,shutil,time,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('old_fetch',ROOT/'output/ot-gpu-comparison-20261203/fetch_original_teachers.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
old.HERE=HERE/'data';old.HERE.mkdir(exist_ok=True);(old.HERE/'images').mkdir(exist_ok=True)
class ThrottledRequests:
    """One request at a time; respect retry headers and persist HTTP429 cooldown."""
    RequestException=old.requests.RequestException
    def __init__(self):self.session=old.requests.Session();self.last=0.;self.cooldown=60.;self.metadata={}
    def get(self,*a,**kw):
        for attempt in range(12):
            time.sleep(max(0.,3.5-(time.monotonic()-self.last)))
            self.last=time.monotonic();response=self.session.get(*a,**kw)
            if response.status_code!=429:
                if response.status_code==200:
                    payload=response.json()
                    for entry in payload.get('rows',[]):
                        row=entry['row'];keys=['image_0_uid','image_1_uid','model_0','model_1','has_label','label_0','label_1']
                        self.metadata[entry['row_idx']]={'viewer_offset':entry['row_idx'],**{k:row.get(k) for k in keys}}
                return response
            delay=max(self.cooldown,float(response.headers.get('Retry-After',0) or 0))
            print(json.dumps({'event':'rate_limit_cooldown','seconds':delay}),flush=True)
            time.sleep(delay)
        response.raise_for_status()
old.requests=ThrottledRequests()
def normalized_caption(text):
    # Exactly the grouping rule used by the original pinned bank selector.
    return ' '.join(unicodedata.normalize('NFKC',text or '').split()).casefold()
def fetch_verified(item):
    path=old.HERE/item['path']
    if path.exists():
        blob=path.read_bytes();pixel_hash,size=old.pixels(blob)
        assert old.sha(blob)==item['sha256'] and pixel_hash==item['decoded_sha256']
        return dict(item,bytes=len(blob),size=size,verified=True,reused=True)
    loc=item['source_locator'];shard_index=int(loc['shard'].split('-')[1])
    offset=shard_index*1486+min(shard_index,570)+loc['row']
    params=dict(dataset=old.DATASET,config='default',split='train',offset=offset,length=1)
    for attempt in range(4):
        try:
            response=old.requests.get('https://datasets-server.huggingface.co/rows',params=params,timeout=(10,50))
            response.raise_for_status();payload=response.json();assert payload['num_rows_total']==959040
            entry=payload['rows'][0];assert entry['row_idx']==offset and not entry['truncated_cells']
            row,side=entry['row'],loc['side']
            assert row[f'image_{side}_uid']==item['uid'],'Source UID mismatch'
            assert row[f'model_{side}']==item['generator'],'Source generator mismatch'
            assert normalized_caption(row['caption'])==normalized_caption(item['prompt']),'Normalized source caption mismatch'
            blob=base64.b64decode(row[f'jpg_{side}'],validate=True)
            assert old.sha(blob)==item['sha256'],'Original JPEG hash mismatch'
            pixel_hash,size=old.pixels(blob);assert pixel_hash==item['decoded_sha256'],'Original RGB hash mismatch'
            temporary=path.with_suffix('.jpg.tmp');temporary.write_bytes(blob);temporary.replace(path)
            return dict(item,bytes=len(blob),size=size,verified=True,viewer_offset=offset,response_bytes=len(response.content),
                source_caption=row['caption'],caption_exact_match=row['caption']==item['prompt'],
                caption_verification='Original selector NFKC/whitespace/casefold normalization',
                transport='public dataset viewer; pinned UID, generator, normalized caption and exact JPEG/RGB hashes verified')
        except (old.requests.RequestException,ValueError):
            if attempt==3:raise
            time.sleep(min(attempt+1,3))
old.fetch=fetch_verified
EXCLUDED_EARLY={6,17,23,25,26,34,41,42,46,67,77,80,83,85,103,107,112,117,120,149,152,155,159,168,170,175,176}
ADDITIONAL=[524,682,519,436,664,295,565,812,694,808,886,730,350,526,441,620,584,372,184,593,784,650,433,445,305,231,530,652,489,710,245,798,434,699,813,717,703,190,329,960,739,857,603,735,397,615,197,338,447,666,219,596,721,882,614,237,210,884,310,428,271,442,527,623,416,466,537,328,981,334,198,248,375,636,851,806,362,275,511,999]
EXCLUDED_HELD={1000,1002,1003,1008,1010,1020,1022,1032,1039,1045,1047,1050,1052,1057,1069,1072,1077,1086,1097,1108,1118,1133,1136,1137,1140,1142,1144,1147,1168,1170,1177,1185,1191,1196}
def main():
    raw=gzip.decompress(old.SOURCE.read_bytes());rows=[json.loads(l) for l in raw.splitlines()]
    eligible_train=sorted((set(range(180))-EXCLUDED_EARLY)|set(ADDITIONAL))
    eligible_test=sorted(set(range(1000,1200))-EXCLUDED_HELD)
    rng=random.Random(329512);rng.shuffle(eligible_train);rng.shuffle(eligible_test)
    train=eligible_train[:128];test=eligible_test[:96];selected=set(train+test)
    selected_rows=[r for r in rows if r['prompt_id'] in selected]
    assert len(selected_rows)==224
    order={pid:i for i,pid in enumerate(train+test)};selected_rows.sort(key=lambda r:order[r['prompt_id']])
    old.save(HERE/'selection.json',{'train_ids':train,'heldout_ids':test,'eligible_train_ids':eligible_train,'eligible_heldout_ids':eligible_test,
      'selection':'Text-reviewed eligible pool; seed329512 shuffle; no image or score selection. Not a representative sample of all1000 original prompts.',
      'prompts':[{'prompt_id':r['prompt_id'],'prompt':r['prompt'],'split':r['split'],'teacher_count':len(r['images'])} for r in selected_rows]})
    jobs=[]
    for r in selected_rows:
      assert r['split']==('train' if r['prompt_id'] in train else 'heldout')
      for i,uid in enumerate(r['uids']):
        item=dict(prompt_id=r['prompt_id'],prompt=r['prompt'],index=i,path=r['images'][i],uid=uid,generator=r['generators'][i],sha256=r['image_sha256'][i],decoded_sha256=r['decoded_hashes'][i],source_locator=r['provenance']['source_locators'][i])
        prior=ROOT/'output/ot-gpu-comparison-20261203/data'/item['path'];target=old.HERE/item['path']
        if prior.exists() and not target.exists():shutil.copy2(prior,target)
        jobs.append(item)
    receipts=[];errors=[];started=time.monotonic()
    def publish():
        prompts=[]
        for r in selected_rows:
            images=sorted([x for x in receipts if x['prompt_id']==r['prompt_id']],key=lambda x:x['index'])
            if len(images)==len(r['images']):
                prompts.append({'prompt_id':r['prompt_id'],'prompt':r['prompt'],'split':r['split'],'teacher_images':images})
        value={'schema_version':1,'dataset':old.DATASET,'dataset_revision':old.REVISION,'source_manifest_sha256':hashlib.sha256(raw).hexdigest(),
          'prompts':prompts,'complete':len(receipts)==len(jobs),'images':len(receipts),'limitations':['Text-screened subset of original1000/200 split; heldout images never used to fit geometry.']}
        tmp=old.HERE/'teacher-manifest.json.tmp';old.save(tmp,value);tmp.replace(old.HERE/'teacher-manifest.json')
        old.save(HERE/'download-progress.json',{'verified':len(receipts),'errors':len(errors),'expected':len(jobs),'complete_prompts':len(prompts),'seconds':time.monotonic()-started})
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
      futures={pool.submit(old.fetch,item):item for item in jobs}
      for f in concurrent.futures.as_completed(futures):
        item=futures[f]
        try:
          receipt=f.result();receipts.append(receipt)
          offset=receipt.get('viewer_offset')
          if offset in old.requests.metadata:
            metadata={**old.requests.metadata[offset],'prompt_id':receipt['prompt_id'],'selected_uid':receipt['uid'],'selected_generator':receipt['generator'],'selected_side':receipt['source_locator']['side'],
                'verified_image_sha256':receipt['sha256']}
            with (old.HERE/'source-pair-labels.jsonl').open('a') as stream:stream.write(json.dumps(metadata)+'\n')
        except Exception as e:
          failure={'prompt_id':item['prompt_id'],'index':item['index'],'error_type':type(e).__name__,'error':str(e)}
          errors.append(failure);print(json.dumps({'event':'download_error',**failure}),flush=True)
          old.save(HERE/'download-errors.json',errors)
        if (len(receipts)+len(errors))%16==0:
          publish()
          progress={'verified':len(receipts),'errors':len(errors),'expected':len(jobs),'seconds':time.monotonic()-started}
          print(json.dumps(progress),flush=True)
    old.save(HERE/'download-errors.json',errors)
    prompts=[]
    for r in selected_rows:
      images=sorted([x for x in receipts if x['prompt_id']==r['prompt_id']],key=lambda x:x['index'])
      if len(images)!=len(r['images']):continue
      prompts.append({'prompt_id':r['prompt_id'],'prompt':r['prompt'],'split':r['split'],'teacher_images':images})
    old.save(old.HERE/'teacher-manifest.json',{'schema_version':1,'dataset':old.DATASET,'dataset_revision':old.REVISION,'source_manifest_sha256':hashlib.sha256(raw).hexdigest(),
      'prompts':prompts,'complete':not errors,'images':len(receipts),'limitations':['Text-screened subset of original1000/200 split; heldout images never used to fit geometry.']})
    old.save(HERE/'download-progress.json',{'verified':len(receipts),'errors':len(errors),'expected':len(jobs),'complete_prompts':len(prompts),'seconds':time.monotonic()-started,'complete':not errors})
    print(json.dumps({'complete':not errors,'prompts':len(prompts),'images':len(receipts),'errors':len(errors)}),flush=True)
if __name__=='__main__':main()
