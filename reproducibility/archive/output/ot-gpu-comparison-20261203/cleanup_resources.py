"""Remove only this completed diagnostic's disposable cloud resources."""
import datetime
import json
import math
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PROJECT = 'project-d7740101-852d-4c59-87c'
VM = 'cs329h-dpo-diag-20261203'
ZONE = 'us-central1-c'
GCLOUD = '/private/tmp/cs329h-gcloud'
NATIVE_PYTHON = '/opt/homebrew/Cellar/python@3.11/3.11.16/Frameworks/Python.framework/Versions/3.11/bin/python3.11'
RESOURCE = f'projects/{PROJECT}/zones/{ZONE}/instances/{VM}'
INSTANCE_ID = '8598179029587017214'
PROMPT_IDS = [70, 275, 511, 999]
TRAIN_COUNTS = [24, 32, 17, 27]


def run(*args, structured=False):
    command = [GCLOUD, *args, '--project=' + PROJECT, '--quiet']
    if structured:
        command.append('--format=json')
    value = subprocess.check_output(command, text=True)
    return json.loads(value) if structured else value


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + '\n')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def require_file(path):
    require(path.is_file() and path.stat().st_size > 1000,
            f'Missing or incomplete local artifact: {path}')


def validate_evaluation(folder, label, expected_counts, expected_identities=None):
    path = folder / 'evaluations' / (label + '.json')
    data = json.loads(path.read_text())
    require(data.get('label') == label, f'Evaluation label mismatch: {path}')
    records = data['records']
    identities = [(r['prompt_id'], r['sample'], r['seed']) for r in records]
    require(len(records) == sum(expected_counts) and len(set(identities)) == len(records),
            f'Incomplete or duplicate evaluation records: {path}')
    require(set(r['prompt_id'] for r in records) == set(PROMPT_IDS),
            f'Evaluation prompt IDs changed: {path}')
    for prompt_id, count in zip(PROMPT_IDS, expected_counts):
        selected = [r for r in records if r['prompt_id'] == prompt_id]
        require(len(selected) == count and {r['sample'] for r in selected} == set(range(count)),
                f'Incomplete prompt evaluation: {path}, prompt {prompt_id}')
    require(all(math.isfinite(r['score']) for r in records), f'Non-finite scores: {path}')
    if expected_identities is not None:
        require(set(identities) == expected_identities, f'Evaluation seeds changed: {path}')
    return set(identities)


def validate_update(folder, label, step, weight, training_ids, heldout_ids,
                    differentiated_steps=None, learning_rate=None):
    require_file(folder / 'adapters' / label / 'pytorch_lora_weights.safetensors')
    require_file(folder / 'adapters' / label / 'training-state.pt')
    update = json.loads((folder / 'updates' / (label + '.json')).read_text())
    require(update.get('event') == 'update' and update.get('label') == label
            and update.get('step') == step and update.get('preservation_weight') == weight,
            f'Update mapping or completion mismatch: {folder.name}/{label}')
    if differentiated_steps is not None:
        require(update.get('full_forward_steps') == 10
                and update.get('differentiated_steps') == differentiated_steps,
                f'Gradient horizon mismatch: {label}')
    if learning_rate is not None:
        require(update.get('learning_rate') == learning_rate, f'Learning rate mismatch: {label}')
    validate_evaluation(folder, label + '-training', TRAIN_COUNTS, training_ids)
    validate_evaluation(folder, label + '-heldout-noise', [4] * 4, heldout_ids)


def validate_artifacts():
    """Read local evidence only; do not invoke cloud tools or write files."""
    require(__debug__, 'Cleanup must run without Python optimization so every existing evidence gate stays active')
    # Never delete the VM until all requested result sets are safely local.
    folder = HERE / 'collected/results/ot-comparison'
    complete = json.loads((folder / 'complete.json').read_text())
    assert complete['steps_per_arm'] == 3
    assert complete['student_counts_each_update'] == TRAIN_COUNTS
    assert complete['frozen_base_unchanged'] is True
    primary_updates = [('common-step1', 1, 0.)] + [
        (f'lambda{weight:g}-step{step}', step, weight)
        for step in [2, 3] for weight in [0., .001, .01]]
    require(len(complete['completed_labels']) == 7
            and set(complete['completed_labels']) == {row[0] for row in primary_updates},
            'Primary comparison does not contain all seven expected updates')
    training_ids = validate_evaluation(folder, 'base-training', TRAIN_COUNTS)
    heldout_ids = validate_evaluation(folder, 'base-heldout-noise', [4] * 4)
    for label, step, weight in primary_updates:
        validate_update(folder, label, step, weight, training_ids, heldout_ids)
    scale = json.loads((HERE / 'collected/results/ot-step-scale/complete.json').read_text())
    assert scale['images'] == 800 and len(scale['scales']) == 8
    assert scale['source_artifacts_unchanged'] is True
    sampler = json.loads((HERE / 'collected/results/ot-sampler-control/complete.json').read_text())
    assert sampler['equivalence_cases'] == 4
    assert sampler['stock_equivalence_passed'] is True
    assert sampler['quality_images'] == 96
    assert sampler['frozen_base_unchanged'] is True
    assert (HERE / 'collected/results/followups.finished').exists()
    adjoint = json.loads((HERE / 'collected/results/ot-adjoint-trace/complete.json').read_text())
    assert adjoint['all_reproduced'] is True
    assert (HERE / 'collected/results/adjoint.finished').exists()
    tail_folder = HERE / 'collected/results/ot-tail-control'
    tail = json.loads((tail_folder / 'complete.json').read_text())
    assert tail['updates'] == 3 and len(tail['completed_labels']) == 3
    assert tail['full_forward_steps'] == 10 and tail['differentiated_steps'] == 2
    assert tail['preservation_weight'] == .01
    assert tail['student_counts_each_update'] == TRAIN_COUNTS
    assert tail['frozen_base_unchanged'] and tail['source_artifacts_unchanged']
    expected_tail = [f'tail2-lambda0.01-step{step}' for step in [1, 2, 3]]
    require(set(tail['completed_labels']) == set(expected_tail), 'Tail update labels changed')
    for step, label in enumerate(expected_tail, 1):
        validate_update(tail_folder, label, step, .01, training_ids, heldout_ids, 2)
    small_folder = HERE / 'collected/results/ot-small-step-control'
    small = json.loads((small_folder / 'complete.json').read_text())
    assert small['updates'] == 3 and len(small['completed_labels']) == 3
    assert small['full_forward_steps'] == 10 and small['differentiated_steps'] == 10
    assert small['learning_rate'] == 1e-8 and small['preservation_weight'] == .01
    assert small['student_counts_each_update'] == TRAIN_COUNTS
    assert small['frozen_base_unchanged'] and small['source_artifacts_unchanged']
    expected_small = [f'full10-lr1e-8-lambda0.01-step{step}' for step in [1, 2, 3]]
    require(set(small['completed_labels']) == set(expected_small), 'Small-step update labels changed')
    require(small.get('saved_step1_features_bitwise_reproduced') is True,
            'Resumed small-step checkpoint was not exactly reproduced')
    restart = json.loads((small_folder / 'resume-checkpoint-validation.json').read_text())
    require(restart.get('passed') is True and restart.get('saved_features_bitwise_equal') is True,
            'Small-step restart validation is missing or failed')
    for step, label in enumerate(expected_small, 1):
        validate_update(small_folder, label, step, .01, training_ids, heldout_ids, 10, 1e-8)
        require_file(small_folder / (label + '-after-features.pt'))
    return {'primary_updates': 7, 'tail_updates': 3, 'small_step_updates': 3,
            'training_images_per_update': 100, 'heldout_images_per_update': 16}


def validate_instance(instance, verified):
    """Reject a same-name replacement or changed disk attachments before deletion."""
    expected_self_link = 'https://www.googleapis.com/compute/v1/' + RESOURCE
    expected_zone = f'https://www.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}'
    expected_disk = f'{expected_zone}/disks/{VM}'
    for record in [verified, instance]:
        require(str(record.get('id')) == INSTANCE_ID, 'Instance ID differs from the authorized current VM')
        require(record.get('name') == VM and record.get('zone') == expected_zone
                and record.get('selfLink') == expected_self_link,
                'Instance project/name/zone differs from the verified current VM')
        require(record.get('machineType') == expected_zone + '/machineTypes/g2-standard-16',
                'Current VM machine type changed')
        require(record.get('labels', {}).get('purpose') == 'pickscore-diagnostics'
                and record.get('labels', {}).get('disposable') == 'true',
                'VM is not labeled as this disposable diagnostic')
        disks = record.get('disks', [])
        require(len(disks) == 1 and disks[0].get('boot') is True
                and disks[0].get('autoDelete') is True
                and disks[0].get('source') == expected_disk,
                'VM must have only its verified disposable boot disk')
    require(instance['creationTimestamp'] == verified['creationTimestamp'],
            'VM creation timestamp differs from verified snapshot')
    require(instance['disks'][0]['source'] == verified['disks'][0]['source'],
            'VM boot disk changed after verification')


def main():
    validate_artifacts()
    verified = json.loads((HERE / 'recovery-small-step/verified-instance.json').read_text())
    live = run('compute', 'instances', 'list', '--filter=name=' + VM, structured=True)
    assert len(live) <= 1
    if live:
        instance = live[0]
        validate_instance(instance, verified)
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
