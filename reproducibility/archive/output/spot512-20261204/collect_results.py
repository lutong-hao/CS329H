"""Collect one explicit result group from the authorized diagnostics VM."""
import argparse,hashlib,json,subprocess,tarfile,datetime
from pathlib import Path,PurePosixPath
from stage_when_ready import run,VM,HERE
def main():
 ap=argparse.ArgumentParser();ap.add_argument('group',choices=['baseline','geometry','main','final','target']);a=ap.parse_args()
 run(['compute','scp',str(HERE/'pack_results.py'),VM+':/tmp/spot512-pack-results.py'])
 response=run(['compute','ssh',VM,f'--command=sudo /opt/cs329h/venv/bin/python /tmp/spot512-pack-results.py {a.group}'])
 receipt=json.loads(response.stdout);target=HERE/Path(receipt['archive']).name
 run(['compute','scp',VM+':'+receipt['archive'],str(target)])
 assert target.stat().st_size==receipt['bytes'];h=hashlib.sha256()
 with target.open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 assert h.hexdigest()==receipt['sha256']
 destination=HERE/'collected';destination.mkdir(exist_ok=True)
 with tarfile.open(target,'r:gz') as tar:
  for member in tar.getmembers():
   path=PurePosixPath(member.name)
   assert member.isfile() and not path.is_absolute() and '..' not in path.parts
   output=destination/member.name;output.parent.mkdir(parents=True,exist_ok=True)
   temp=output.with_suffix(output.suffix+'.collecting')
   with tar.extractfile(member) as source,temp.open('wb') as sink:
    for block in iter(lambda:source.read(1024**2),b''):sink.write(block)
   temp.replace(output)
 receipt['collected_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 (HERE/f'collection-{a.group}-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 with (HERE/'collection-ledger.jsonl').open('a') as ledger:ledger.write(json.dumps(receipt)+'\n')
 target.unlink();print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
