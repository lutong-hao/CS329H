import hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
expected=json.loads((HERE/'recovery-input-receipt.json').read_text())['sha256']
remote="""set -e
python3 - <<'VERIFY'
import hashlib
h=hashlib.sha256()
with open('cs329h-recovery-results.tgz','rb') as f:
 for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
assert h.hexdigest()=='EXPECTED', 'Recovery archive checksum mismatch'
print('Recovery archive checksum verified')
VERIFY
sudo mv cs329h-recovery-results.tgz /opt/cs329h/recovery-results.tgz
sudo mv cs329h-resume-code.tgz /opt/cs329h/resume-code.tgz
sudo mv cs329h-teacher-data.tgz /opt/cs329h/teacher-data.tgz
sudo mv cs329h-payload.tgz /opt/cs329h/payload.tgz
sudo touch /opt/cs329h/payload.ready /opt/cs329h/run.ready
""".replace('EXPECTED',expected)
subprocess.run(['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203','--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c','--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key','--quiet','--command='+remote],check=True)
