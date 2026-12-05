"""Render the latest locally mirrored cloud metrics as a standalone HTML report."""
import argparse
import json
import time
from html import escape
from pathlib import Path


def render(snapshot):
    data = json.loads(snapshot.read_text())
    parts = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<meta http-equiv="refresh" content="60"><title>SigLIP2 training progress</title>',
             '<style>body{font:16px/1.55 system-ui;color:#162d35;background:#f8faf9;margin:36px auto;max-width:880px;padding:0 20px}h1{font-size:2rem}h2{font-size:1.25rem;margin:1.8rem 0 .5rem}p{margin:.4rem 0}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:right;padding:.3rem .6rem;border-bottom:1px solid #d0dbd9;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#e9f0ef;padding:.6rem}small{color:#425b63}</style>',
             '<h1>SigLIP2 training progress</h1>',
             '<p>60,000 training comparisons · Five residual SwiGLU blocks · 45,428,737 trainable parameters</p>',
             '<small>Latest cloud reading '+escape(data["checked_utc"])+'</small>']
    for key, label in [('scaled-results/prepare.log','60k data preparation'),
                       ('full-results/job.log','12k baseline'),('overnight-results/job.log','18k baseline'),
                       ('scaled-results/train.log','Expanded model')]:
        if key in data:
            parts.extend(['<h2>'+label+'</h2><pre>',escape('\n'.join(data[key])),'</pre>'])
    for key,title in [('scaled-results/scaled-curve.json','60k model'),('scaled-18k/scaled-curve.json','18k model'),
                      ('deep-preview/scaled-curve.json','1,024-pair pilot')]:
        if key not in data:
            continue
        parts.append('<h2>'+title+' validation</h2><table><tr><th>Epoch</th><th>Step</th><th>Training loss</th><th>Validation loss</th><th>Pair accuracy</th></tr>')
        for row in data[key]:
            parts.append('<tr><td>{epoch:.2f}</td><td>{step}</td><td>{train_loss:.3f}</td><td>{validation_loss:.3f}</td><td>{validation_accuracy:.1%}</td></tr>'.format(**row))
        parts.append('</table>')
    for key,title in [('full-results/report.json','12k'),('overnight-results/report.json','18k'),('scaled-results/report.json','60k')]:
        if key in data:
            parts.append('<h2>'+title+' held-out test</h2><table><tr><th>Model</th><th>Accuracy</th><th>95% interval</th></tr>')
            for name,res in data[key]['models'].items():
                lo,hi=res['accuracy_ci']
                parts.append(f"<tr><td>{escape(name)}</td><td>{res['accuracy']:.1%}</td><td>{lo:.1%}–{hi:.1%}</td></tr>")
            parts.append('</table>')
    target=snapshot.with_name('training-progress.html')
    stage=target.with_suffix('.tmp')
    stage.write_text('\n'.join(parts))
    stage.replace(target)
    return 'scaled-results/report.json' in data


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    deadline=time.monotonic()+24*3600
    while not render(args.snapshot) and args.watch and time.monotonic()<deadline:
        time.sleep(60)
