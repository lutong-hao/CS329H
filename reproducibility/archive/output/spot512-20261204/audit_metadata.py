"""Read bounded Parquet metadata ranges, never JPEG columns, from pinned source.
Audit whether cross-prompt UID exclusions preferentially remove human winners.
"""
import argparse,concurrent.futures,gzip,importlib.util,json,threading,time,collections
from pathlib import Path
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('public_banks',ROOT/'output/gpu-diagnostics-20261203/code/distillation/public_banks.py')
pb=importlib.util.module_from_spec(spec);spec.loader.exec_module(pb)
COLS=list(pb.METADATA_COLUMNS)+['best_image_uid']
def read_metadata_coalesced(stream):
 """Combine small neighboring metadata reads, explicitly excluding JPEG chunks."""
 parquet=pq.ParquetFile(stream,pre_buffer=False);wanted=[];forbidden=[]
 for index in range(parquet.num_row_groups):
  group=parquet.metadata.row_group(index)
  for j in range(group.num_columns):
   column=group.column(j)
   start=min(v for v in [column.data_page_offset,column.dictionary_page_offset] if v is not None and v>=0)
   interval=(start,start+column.total_compressed_size)
   if column.path_in_schema in COLS:wanted.append(interval)
   if column.path_in_schema in ['jpg_0','jpg_1']:forbidden.append(interval)
 spans=[]
 for start,end in sorted(wanted):
  if spans and start-spans[-1][1]<=8192 and end-spans[-1][0]<=1024**2 and not any(lo<end and hi>spans[-1][1] for lo,hi in forbidden):
   spans[-1]=(spans[-1][0],end)
  else:spans.append((start,end))
 for start,end in spans:
  assert not any(lo<end and hi>start for lo,hi in forbidden),'JPEG chunk overlaps metadata prefetch'
  stream.seek(start);stream.read(end-start)
 return parquet.read(columns=COLS,use_threads=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=8)
 ap.add_argument('--cache-only',action='store_true');ap.add_argument('--report',default='metadata-selection-audit.json');a=ap.parse_args()
 items=json.loads((HERE/'pinned-source-index.json').read_text());cache=HERE/'metadata-audit';cache.mkdir(exist_ok=True)
 if a.limit:items=items[:a.limit]
 if a.cache_only:items=[item for item in items if (cache/Path(item['path']).name).exists()]
 basebudget=pb.TransferBudget(HERE/'metadata-transfer.json',1024**3,{'dataset':pb.DATASET,'revision':pb.REVISION,'columns':COLS})
 lock=threading.Lock();rate_lock=threading.Lock();next_request=[0.]
 class Budget:
  def reserve(self,n):
   with lock:basebudget.reserve(n)
 def download(item):
  target=cache/Path(item['path']).name
  if target.exists():return target
  with pb.RangeFile(item,Budget(),max_range_bytes=16*1024**2) as stream:
   original=stream.session.get
   def limited(*args,**kwargs):
    with rate_lock:
     wait=max(0.,next_request[0]-time.monotonic());next_request[0]=max(next_request[0],time.monotonic())+.3
    if wait:time.sleep(wait)
    return original(*args,**kwargs)
   stream.session.get=limited
   table=read_metadata_coalesced(stream)
  temp=target.with_suffix('.tmp');pq.write_table(table,temp,compression='zstd');temp.replace(target);return target
 started=time.monotonic();done=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(download,item):item for item in items}
  for f in concurrent.futures.as_completed(futures):
   done.append(f.result())
   if len(done)%4==0 and not a.cache_only:
    r={'downloaded_metadata_shards':len(done),'expected':len(items),'reserved_bytes':basebudget.used,'seconds':time.monotonic()-started}
    pb.atomic_json(HERE/'metadata-audit-progress.json',r);print(json.dumps(r),flush=True)
 source=ROOT/'output/gpu-diagnostics-20261203/code/results/public1k-debug-2026-12-03/public1k64-inputs-256-min14-dev200-fp32/data/comparisons.jsonl.gz'
 original=[json.loads(l) for l in gzip.decompress(source.read_bytes()).splitlines()];selected={uid for r in original for uid in r['uids']}
 selected_owner={uid:r['prompt_id'] for r in original for uid in r['uids']};prompt_outcomes={};selected_outcomes={}
 current_ids=set(json.loads((HERE/'selection.json').read_text())['train_ids'])
 current_selected={uid for r in original if r['prompt_id'] in current_ids for uid in r['uids']}
 provenance={(Path(loc['shard']).name,loc['row'],loc['side']):uid for r in original for uid,loc in zip(r['uids'],r['provenance']['source_locators'])}
 owners={};prompt_ids={};models={};best_consistency=collections.Counter();canonical_labels=collections.Counter();row_count=0
 for path in sorted(done):
  for row_index,r in enumerate(pq.read_table(path).to_pylist()):
   row_count+=1;key=pb.normalized(r['caption']);pid=prompt_ids.setdefault(key,len(prompt_ids))
   labeled=bool(r['has_label']) and (r['label_0'],r['label_1']) in [(1.,0.),(0.,1.)]
   if labeled:best_consistency[str(r['best_image_uid']==r['image_0_uid' if r['label_0']==1 else 'image_1_uid'])]+=1
   for side in [0,1]:
    uid=r[f'image_{side}_uid'];model=r[f'model_{side}'];mid=models.setdefault(model,len(models))
    if not isinstance(uid,str) or not uid:continue
    # owner, model, wins, losses, unlabeled/tied, appearances, prompt_conflict, model_conflict, any_sdxl
    record=owners.setdefault(uid,[pid,mid,0,0,0,0,False,False,False]);record[6]|=record[0]!=pid;record[7]|=record[1]!=mid
    record[8]|=isinstance(model,str) and model.startswith('stable-diffusion-xl')
    outcome=2 if labeled and r[f'label_{side}']==1 else (3 if labeled else 4)
    record[outcome]+=1;record[5]+=1
    # Original locators sometimes include a data/ prefix; compare basenames.
    key=(path.name,row_index,side)
    if provenance.get(key)==uid:
     canonical_labels[{2:'wins',3:'losses',4:'ties_or_unlabeled'}[outcome]]+=1
 modelnames={i:name for name,i in models.items()};groups={};selected_pairs=collections.Counter();current_pairs=collections.Counter()
 eligible_per_prompt=collections.Counter(r[0] for r in owners.values() if r[8] and not(r[6] or r[7]));richness_groups={}
 for uid,r in owners.items():
  if uid in selected:
   selected_outcomes[uid]={'prompt_id':selected_owner[uid],'wins':r[2],'losses':r[3],'ties_or_unlabeled':r[4],'prompt_conflict':r[6],'model_conflict':r[7]}
   counts=prompt_outcomes.setdefault(selected_owner[uid],collections.Counter());counts['uids']+=1
   counts['uids_with_any_win']+=r[2]>0;counts['wins']+=r[2];counts['losses']+=r[3];counts['ties_or_unlabeled']+=r[4]
  for chosen,counts in [(selected,selected_pairs),(current_selected,current_pairs)]:
   if uid in chosen:
    counts['wins']+=r[2];counts['losses']+=r[3];counts['ties_or_unlabeled']+=r[4];counts['uids']+=1
    counts['uids_with_any_win']+=r[2]>0;counts['conflicting_uids']+=r[6] or r[7]
  if not r[8]:continue
  excluded=r[6] or r[7];group=groups.setdefault('excluded_conflict' if excluded else 'eligible_no_conflict',collections.Counter())
  group['uids']+=1;group['uids_with_any_win']+=r[2]>0;group['wins']+=r[2];group['losses']+=r[3];group['ties_or_unlabeled']+=r[4]
  group['prompt_conflicts']+=r[6];group['model_conflicts']+=r[7]
  if not excluded:
   n=eligible_per_prompt[r[0]];bucket='32+' if n>=32 else ('16-31' if n>=16 else '1-15')
   counts=richness_groups.setdefault(bucket,collections.Counter());counts['uids']+=1;counts['uids_with_any_win']+=r[2]>0
   counts['wins']+=r[2];counts['losses']+=r[3]
 report={'complete_source_scan':len(done)==645,'shards':len(done),'rows':row_count,'best_uid_agrees_with_positive_label':dict(best_consistency),
    'sdxl_uid_groups':{k:dict(v) for k,v in groups.items()},'original_selected_bank_uid_labels':dict(selected_pairs),
    'current128_train_selected_uid_labels':dict(current_pairs),'original_canonical_provenance_labels':dict(canonical_labels),
    'eligible_sdxl_by_prompt_bank_size':{k:dict(v) for k,v in richness_groups.items()},
    'limitations':['Partial scans underestimate cross-prompt conflicts until all645 shards are scanned.','An image winning one comparison need not beat every other image or a newly generated SD1.5 image.',
       'Source is pinned to the manifest revision; no image columns downloaded.']}
 report['selected_prompt_uid_outcomes']={str(k):dict(v) for k,v in prompt_outcomes.items()}
 pb.atomic_json(HERE/a.report,report)
 pb.atomic_json(HERE/Path(a.report).with_name(Path(a.report).stem+'-selected-uids.json'),selected_outcomes)
 print(json.dumps({k:v for k,v in report.items() if k!='selected_prompt_uid_outcomes'},indent=2),flush=True)
if __name__=='__main__':main()
