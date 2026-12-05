"""Remove only this completed diagnostic's disposable cloud resources."""
import datetime
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PROJECT = 'project-d7740101-852d-4c59-87c'
VM = 'cs329h-dpo-diag-20261203'
ZONE = 'europe-west4-b'
GCLOUD = '/private/tmp/cs329h-gcloud'
NATIVE_PYTHON = '/opt/homebrew/Cellar/python@3.11/3.11.16/Frameworks/Python.framework/Versions/3.11/bin/python3.11'
RESOURCE = f'projects/{PROJECT}/zones/{ZONE}/instances/{VM}'


def run(*args, structured=False):
    command = [GCLOUD, *args, '--project=' + PROJECT, '--quiet']
    if structured:
        command.append('--format=json')
    value = subprocess.check_output(command, text=True)
    return json.loads(value) if structured else value


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + '\n')


def main():
    # Never delete the VM until all requested result sets are safely local.
    groups = ['root-cause', 'precision-control', 'cfg-transfer',
              'deterministic-resize', 'adam-trust-deterministic',
              'dpo-stratification', 'baseline-quality', 'public-confirmation']
    complete = {}
    for group in groups:
        folder = HERE / 'collected/results' / group
        complete[group] = json.loads((folder / 'complete.json').read_text())
        assert not (folder / 'failure.json').exists(), group
    assert complete['dpo-stratification']['total_updates'] == 128
    assert complete['baseline-quality']['images'] == 64
    assert complete['public-confirmation']['images'] == 128
    assert complete['public-confirmation']['prompts'] == 32
    for group, arms in [('adam-trust-deterministic', ['plain_adam', 'backtracked_adam']),
                        ('dpo-stratification', ['iid', 'stratified'])]:
        for arm in arms:
            path = HERE / 'collected/results' / group / arm / 'pytorch_lora_weights.safetensors'
            assert path.stat().st_size > 1000, path
    live = run('compute', 'instances', 'list', '--filter=name=' + VM, structured=True)
    assert len(live) <= 1
    if live:
        instance = live[0]
        assert instance['zone'].endswith('/' + ZONE)
        assert instance.get('labels', {}).get('purpose') == 'pickscore-diagnostics'
        assert all(disk['autoDelete'] for disk in instance['disks'])
        run('compute', 'instances', 'delete', VM, '--zone=' + ZONE)
    absent_instances = run('compute', 'instances', 'list', '--filter=name=' + VM, structured=True)
    absent_disks = run('compute', 'disks', 'list', '--filter=name=' + VM, structured=True)
    assert not absent_instances and not absent_disks
    deleted_at = datetime.datetime.now(datetime.timezone.utc)
    save('cloud-compute-cleanup.json', dict(instances=absent_instances, disks=absent_disks,
                                          absence_verified_at_utc=deleted_at.isoformat()))
    constraint = 'constraints/compute.vmExternalIpAccess'
    policy = run('resource-manager', 'org-policies', 'describe', constraint, structured=True)
    save('external-ip-policy-before-restore.json', policy)
    if policy.get('listPolicy', {}).get('allValues') != 'DENY':
        assert policy.get('listPolicy', {}).get('allowedValues') == [RESOURCE], 'Unexpected concurrent policy change'
        assert policy.get('etag'), 'Missing policy concurrency token'
        restored = dict(constraint=constraint, etag=policy['etag'], listPolicy=dict(allValues='DENY'))
        save('restore-external-ip-policy-current.json', restored)
        run('resource-manager', 'org-policies', 'set-policy', str(HERE / 'restore-external-ip-policy-current.json'))
    effective = run('resource-manager', 'org-policies', 'describe', constraint, '--effective', structured=True)
    assert effective.get('listPolicy', {}).get('allValues') == 'DENY'
    save('external-ip-policy-restored.json', effective)
    for suffix in ['iap', 'deny']:
        name = VM + '-' + suffix
        rules = run('compute', 'firewall-rules', 'list', '--filter=name=' + name, structured=True)
        if rules:
            assert len(rules) == 1 and rules[0].get('targetTags') == [VM]
            run('compute', 'firewall-rules', 'delete', name)
    key_cleanup = HERE.parent / 'gpu-diagnostics-20261203/remove_task_ssh_key.py'
    if not (HERE / 'ssh-key-cleanup.json').exists():
        subprocess.run([NATIVE_PYTHON, str(key_cleanup)], check=True)
        save('ssh-key-cleanup.json', dict(temporary_project_key_removed=True))
    for path in [Path('/private/tmp/cs329h-diagnostic-key'), Path('/private/tmp/cs329h-diagnostic-key.pub')]:
        if path.exists():
            path.unlink()
    remaining_rules = run('compute', 'firewall-rules', 'list', '--filter=name~^' + VM + '-', structured=True)
    assert not remaining_rules
    ledger = json.loads((HERE / 'budget-ledger.json').read_text())
    started = datetime.datetime.fromisoformat(ledger['creation_timestamp'])
    hours = (deleted_at - started).total_seconds() / 3600
    estimate = hours * ledger['vm_disk_ip_hourly_usd']
    ledger.update(status='COMPLETE_CLEANED_UP', deletion_verified_at_utc=deleted_at.isoformat(),
                  creation_to_absence_hours=hours, followup_vm_disk_ip_estimate_usd=estimate,
                  combined_vm_disk_ip_estimate_usd=estimate + ledger['previous_vm_disk_ip_estimate_usd'],
                  billing_verified=False,
                  cost_scope='Creation-to-verified-absence estimate for diagnostic VM/disk/IP; includes earlier pilot estimate. Excludes small failed-attempt disk charges, transfer, tax, and unrelated project resources.',
                  external_ip_policy_restored='DENY', disposable_vm_and_disk_absent=True,
                  diagnostic_firewalls_absent=True, temporary_project_ssh_key_removed=True,
                  local_temporary_ssh_key_removed=True)
    save('budget-ledger.json', ledger)
    print(json.dumps(ledger, indent=2))


if __name__ == '__main__':
    main()
