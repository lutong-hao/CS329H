"""Idempotent cleanup of this exact disposable VM and its temporary access.
Run only after collecting artifacts. Refuses to touch a replacement VM or a
policy someone has expanded since this task installed its singleton exception.
"""
import datetime,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT='project-d7740101-852d-4c59-87c';VM='cs329h-dpo-diag-20261203';ZONE='us-central1-c'
RESOURCE=f'projects/{PROJECT}/zones/{ZONE}/instances/{VM}'
def call(*args,structured=False):
 command=['sh',str(HERE/'gcloud.sh'),*args,'--project='+PROJECT,'--quiet']
 if structured:command.append('--format=json')
 value=subprocess.check_output(command,text=True)
 return json.loads(value) if structured else value
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2)+'\n')
def main():
 ledger=json.loads((HERE/'budget-ledger.json').read_text())
 vms=call('compute','instances','list','--filter=name='+VM,structured=True)
 if vms:
  if len(vms)!=1 or str(vms[0]['id'])!=str(ledger['id']):raise RuntimeError('Replacement/extra VM exists; refusing cleanup')
  call('compute','instances','delete',VM,'--zone='+ZONE)
 disks=call('compute','disks','list','--filter=name='+VM,structured=True)
 if disks:raise RuntimeError('A disk remains; inspect its identity before deleting')
 current=call('resource-manager','org-policies','describe','constraints/compute.vmExternalIpAccess',structured=True)
 if current.get('listPolicy',{}).get('allValues')!='DENY':
  if current.get('listPolicy',{}).get('allowedValues')!=[RESOURCE]:raise RuntimeError('Policy changed by another actor; refusing to overwrite')
  policy={'constraint':'constraints/compute.vmExternalIpAccess','etag':current['etag'],'listPolicy':{'allValues':'DENY'}}
  save('restore-external-ip-policy.json',policy)
  call('resource-manager','org-policies','set-policy',str(HERE/'restore-external-ip-policy.json'))
 for suffix in ['iap','deny']:
  name=VM+'-'+suffix
  if call('compute','firewall-rules','list','--filter=name='+name,structured=True):call('compute','firewall-rules','delete',name)
 pub=Path('/private/tmp/spot512-key.pub');identity=None
 if pub.exists():
  identity=pub.read_text().split()[1]
  info=call('compute','project-info','describe',structured=True)
  items=info.get('commonInstanceMetadata',{}).get('items',[])
  existing=next((i['value'] for i in items if i['key']=='ssh-keys'),'')
  lines=existing.splitlines();remaining=[line for line in lines if identity not in line]
  if len(remaining)!=len(lines):
   if remaining:
    path=HERE/'remaining-public-ssh-keys.txt';path.write_text('\n'.join(remaining)+'\n')
    call('compute','project-info','add-metadata','--metadata-from-file=ssh-keys='+str(path));path.unlink()
   else:call('compute','project-info','remove-metadata','--keys=ssh-keys')
  for path in [pub,Path('/private/tmp/spot512-key')]:path.unlink(missing_ok=True)
 verification={'instances':call('compute','instances','list','--filter=name='+VM,structured=True),
     'disks':call('compute','disks','list','--filter=name='+VM,structured=True),
     'policy':call('resource-manager','org-policies','describe','constraints/compute.vmExternalIpAccess',structured=True),
     'firewalls':call('compute','firewall-rules','list','--filter=name~'+VM,structured=True)}
 assert not verification['instances'] and not verification['disks'] and not verification['firewalls']
 assert verification['policy'].get('listPolicy',{}).get('allValues')=='DENY'
 if identity:
  info=call('compute','project-info','describe',structured=True)
  ssh=next((i['value'] for i in info.get('commonInstanceMetadata',{}).get('items',[]) if i['key']=='ssh-keys'),'')
  assert identity not in ssh
 verification['task_ssh_key_removed']=identity is not None
 verification['local_private_key_absent']=not Path('/private/tmp/spot512-key').exists()
 assert verification['local_private_key_absent']
 now=datetime.datetime.now(datetime.timezone.utc)
 elapsed=(now-datetime.datetime.fromisoformat(ledger['creation_timestamp'])).total_seconds()/3600
 ledger.update(status='CLEANED_UP',completed_utc=now.isoformat(),elapsed_hours=elapsed,
      estimated_vm_disk_ip_usd=min(elapsed,ledger['max_seconds']/3600)*ledger['hourly_vm_disk_ip_usd'])
 save('budget-ledger.json',ledger)
 save('cleanup-verification.json',verification)
 print(json.dumps({'cleanup_complete':True,'estimated_vm_disk_ip_usd':ledger['estimated_vm_disk_ip_usd'],'billing_verified':False}))
if __name__=='__main__':main()
