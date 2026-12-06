"""Render exactly the three figures in current_report.pdf from saved observations."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
for script, args in [('verify_semantic_statistics.py', []),
                     ('plot_synthetic.py', []),
                     ('plot_sensitivity_accuracy.py', []),
                     ('plot_semantic_responses.py', ['--confidence-bands'])]:
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)
print('Reproduced the three current paper figures. No model training or inference was run.')
