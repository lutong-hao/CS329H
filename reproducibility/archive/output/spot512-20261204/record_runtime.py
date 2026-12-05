"""Record package versions, resolved model snapshots and executed Python sources."""
import datetime,hashlib,importlib.metadata,json,platform,shutil,subprocess
from pathlib import Path
def main():
 root=Path('/opt/cs329h');code=root/'code';out=root/'results/runtime';out.mkdir(parents=True,exist_ok=True)
 snapshots=[]
 for repo in sorted((root/'model-cache/hub').glob('models--*')):
  snapshots.append({'repository':repo.name,'snapshot_commits':[p.name for p in sorted((repo/'snapshots').glob('*')) if p.is_dir()]})
 sources=sorted((code/'distillation').rglob('*.py'))+[p for p in code.glob('*.py') if p.name.startswith(('gpu512_','gpu_ot_','spot_controls','gated_sampling','resume_utils'))]
 files=[]
 for source in sources:
  rel=source.relative_to(code);destination=out/'code'/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
  files.append({'path':str(rel),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
 packages={}
 for name in ['torch','diffusers','transformers','peft','accelerate','safetensors','geomloss','numpy','Pillow']:
  try:packages[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:packages[name]=None
 result={'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'python':platform.python_version(),'packages':packages,'model_snapshots':snapshots,'sources':files,
     'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
     'scope':'Current common runtime and staged main source; earlier pilots also preserve their own executed source files.'}
 (out/'provenance.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='sources'}),flush=True)
if __name__=='__main__':main()
