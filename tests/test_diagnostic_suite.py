import json
from pathlib import Path
import sys

from distillation.diagnostic_suite import execute, plan


def test_pilot_controls_share_initialization_and_fixed_prompts():
    commands = plan(Path('/source'), Path('/output'), updates=20, profile='pilot')
    assert len(commands) == 7
    assert '--numerics' in commands[0]
    assert commands[1][commands[1].index('--mode') + 1] == 'reward'
    for command in commands:
        assert command[command.index('--prompts') + 1] == '2'
        assert command[command.index('--updates') + 1] == '20'
    controls = [c for c in commands if c[c.index('--mode') + 1] == 'selective']
    assert {(c[c.index('--student-samples') + 1], c[c.index('--preservation-weight') + 1])
            for c in controls} == {(str(n), str(w)) for n in (2, 4) for w in (0, .001, .01)}
    assert all(c[c.index('--initialization') + 1] == '/output/selective-s2-p0/initialization.pt'
               for c in commands[1:])


def test_deadline_retains_partial_results_and_never_starts_next_case(tmp_path):
    marker = tmp_path / 'should-not-exist'
    commands = [[sys.executable, '-c', 'import time; print("started", flush=True); time.sleep(60)'],
                [sys.executable, '-c', f'from pathlib import Path; Path({str(marker)!r}).touch()']]
    report = execute(commands, tmp_path, .3)
    assert report['status'] == 'deadline_reached'
    assert len(report['cases']) == 1
    assert not marker.exists()
    assert 'started' in (tmp_path / 'case-00.log').read_text()
    assert json.loads((tmp_path / 'suite-report.json').read_text())['status'] == 'deadline_reached'


def test_failed_case_stops_suite(tmp_path):
    report = execute([[sys.executable, '-c', 'raise SystemExit(7)'],
                      [sys.executable, '-c', 'pass']], tmp_path, 5)
    assert report['status'] == 'failed'
    assert len(report['cases']) == 1
    assert report['cases'][0]['exit_code'] == 7
