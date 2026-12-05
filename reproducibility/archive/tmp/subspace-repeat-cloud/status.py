from pathlib import Path
import json,os,subprocess
root=Path('/home/gabrielvisotsky/subspace-repeat-20261205')
files=list((root/'output/report-analysis-linear-20261205/evidence/repeated_folds').glob('*.json'))
print('Completed outer folds:',len(files),'/ 15')
if (root/'exit-code').exists():print('Exit code:',(root/'exit-code').read_text().strip())
if (root/'run.pid').exists():
 try:os.kill(int((root/'run.pid').read_text()),0);print('Launcher process is present')
 except ProcessLookupError:print('Launcher process ended')
if (root/'run.log').exists():print('\n'.join((root/'run.log').read_text().splitlines()[-12:]))
