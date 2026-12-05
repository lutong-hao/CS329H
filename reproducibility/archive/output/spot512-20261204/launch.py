"""One disposable L4, same previously authorized exact VM resource and safeguards."""
import json,subprocess,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT='project-d7740101-852d-4c59-87c';VM='cs329h-dpo-diag-20261203';ZONE='us-central1-c'
def call(*args,structured=False):
    cmd=['sh',str(HERE/'gcloud.sh'),*args,'--project='+PROJECT,'--quiet']
    if structured:cmd.append('--format=json')
    out=subprocess.check_output(cmd,text=True)
    return json.loads(out) if structured else out
def save(name,x):(HERE/name).write_text(json.dumps(x,indent=2)+'\n')
def main():
    global ZONE
    live=call('compute','instances','list','--filter=name='+VM,structured=True)
    if live:raise RuntimeError('Existing same-name VM; refusing duplicate launch')
    policy=call('resource-manager','org-policies','describe','constraints/compute.vmExternalIpAccess',structured=True)
    save('original-external-ip-policy.json',policy)
    if policy.get('listPolicy',{}).get('allValues')!='DENY':raise RuntimeError('Unexpected policy; do not overwrite')
    deadline=datetime.datetime.fromisoformat('2026-12-04T21:01:44+00:00')
    seconds=min(32400,int((deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds())-600)
    if seconds<3600:raise RuntimeError('Insufficient time before task deadline')
    choices=[(z,m) for z in ['us-central1-a','us-central1-b','us-central1-c'] for m in ['g2-standard-16','g2-standard-8','g2-standard-4','g2-standard-32']]
    for ZONE,machine in choices:
        # Every listed machine has one L4 and costs at most$1.7344/h before disk/IP.
        args=['compute','instances','create',VM,'--zone='+ZONE,'--machine-type='+machine,
          '--image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261125','--image-project=deeplearning-platform-release',
          '--boot-disk-size=150GB','--boot-disk-type=pd-balanced','--boot-disk-auto-delete',
          '--provisioning-model=STANDARD','--maintenance-policy=TERMINATE','--no-restart-on-failure',
          '--max-run-duration='+str(seconds)+'s','--instance-termination-action=DELETE','--no-service-account','--no-scopes',
          '--no-address','--tags='+VM,'--labels=purpose=pickscore-diagnostics,budget-usd=30,disposable=true,experiment=spot512',
          '--metadata-from-file=startup-script='+str(HERE/'bootstrap.sh')]
        try:instance=call(*args,structured=True)[0]
        except subprocess.CalledProcessError:
            if call('compute','instances','list','--filter=name='+VM,structured=True):raise
            continue
        save('instance.json',instance);break
    else:raise RuntimeError('No capacity for listed L4 shapes in approved zone')
    assert instance['scheduling']['instanceTerminationAction']=='DELETE'
    assert len(instance['disks'])==1 and instance['disks'][0]['autoDelete']
    rates={'g2-standard-4':.706832276,'g2-standard-8':.853624312,'g2-standard-16':1.147208384,'g2-standard-32':1.734376528}
    hourly=rates[machine]+.02054794520547945+.005
    save('budget-ledger.json',{'budget_usd':30,'vm':VM,'id':instance['id'],'zone':ZONE,'machine':machine,
       'creation_timestamp':instance['creationTimestamp'],'hourly_vm_disk_ip_usd':hourly,'max_seconds':seconds,
       'max_vm_disk_ip_usd':seconds/3600*hourly,'reserve_usd':10,'status':'PRIVATE_VM_CREATED','billing_verified':False})
    for suffix,args in [('iap',['--priority=800','--allow=tcp:22','--source-ranges=35.235.240.0/20']),
                        ('deny',['--priority=900','--action=DENY','--rules=all','--source-ranges=0.0.0.0/0'])]:
        if call('compute','firewall-rules','list','--filter=name='+VM+'-'+suffix,structured=True):raise RuntimeError('Firewall already exists')
        call('compute','firewall-rules','create',VM+'-'+suffix,'--network=default','--direction=INGRESS','--target-tags='+VM,*args)
    resource=f'projects/{PROJECT}/zones/{ZONE}/instances/{VM}'
    current=call('resource-manager','org-policies','describe','constraints/compute.vmExternalIpAccess',structured=True)
    assert current.get('listPolicy',{}).get('allValues')=='DENY'
    exception={'constraint':'constraints/compute.vmExternalIpAccess','etag':current['etag'],'listPolicy':{'allowedValues':[resource]}}
    save('external-ip-exception.json',exception)
    call('resource-manager','org-policies','set-policy',str(HERE/'external-ip-exception.json'))
    call('compute','instances','add-access-config',VM,'--zone='+ZONE,'--network-interface=nic0','--network-tier=STANDARD')
    print(json.dumps({'launched':True,'machine':machine,'zone':ZONE,'id':instance['id'],'max_vm_disk_ip_usd':seconds/3600*hourly}),flush=True)
if __name__=='__main__':main()
