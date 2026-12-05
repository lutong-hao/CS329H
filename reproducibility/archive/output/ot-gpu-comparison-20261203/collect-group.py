"""Back up one completed optional result group without re-copying primary tensors."""
import argparse
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('group',choices=['ot-step-scale','ot-step-scale-attempt1','ot-tail-control','ot-small-step-control'])
group=parser.parse_args().group
common=['--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c',
        '--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key','--quiet']
archive='/tmp/cs329h-'+group+'.tgz'
command="""sudo python3 - <<'REMOTE_PY'
from pathlib import Path
import subprocess
root=Path('/opt/cs329h/results')
group=GROUP_VALUE
archive=ARCHIVE_VALUE
files=[group]
for name in [group+'.log', 'ot-small-step-resume.log' if group=='ot-small-step-control' else group+'-resume.log']:
 if (root/name).exists(): files.append(name)
subprocess.run(['tar','--warning=no-file-changed','--use-compress-program=gzip -1','-cf',archive,'-C',str(root),*files],check=True)
Path(archive).chmod(0o644)
REMOTE_PY""".replace('GROUP_VALUE',repr(group)).replace('ARCHIVE_VALUE',repr(archive))
subprocess.run(['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203',*common,'--command='+command],check=True)
local=HERE/'collected'/(group+'-latest.tgz')
subprocess.run(['/private/tmp/cs329h-gcloud','compute','scp','cs329h-dpo-diag-20261203:'+archive,str(local),*common],check=True)
subprocess.run(['tar','-xzf',str(local),'-C',str(HERE/'collected/results')],check=True)
print('Collected '+group)
