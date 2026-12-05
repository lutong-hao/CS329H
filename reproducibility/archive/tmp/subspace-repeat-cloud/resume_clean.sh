#!/bin/bash
set -euo pipefail
root=/home/gabrielvisotsky/subspace-repeat-20261205
cd "$root"
exec 8>clean-run.lock
flock -n 8
exec > >(tee -a clean-run.log /dev/ttyS0) 2>&1
if test -f clean-complete; then exit 0; fi
if test -f repeat_subspace_linear_heads.py; then mv repeat_subspace_linear_heads.py preference/; fi
if test -f clean_subspace_coverage.py; then mv clean_subspace_coverage.py preference/; fi
if test -f cv-prompt-groups.json; then mv cv-prompt-groups.json output/preference/semantic-expanded/run/full/; fi
out=output/report-analysis-linear-20261205/evidence
if ! test -f grouping-migrated; then
 if test -d "$out/repeated_folds"; then mv "$out/repeated_folds" "$out/repeated_folds_raw_ids"; fi
 for filename in linear_heads_repeated.json linear_heads_repeated_prompt_metrics.npz; do
  if test -f "$out/$filename"; then mv "$out/$filename" "$out/raw-id-$filename"; fi
 done
 touch grouping-migrated
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/runtime"
/usr/bin/python3 -c 'import sys,resource; sys.path.insert(0,"preference"); import repeat_subspace_linear_heads as m; m.initialize(); peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; print("CLEAN MEMORY PREFLIGHT KiB",peak,flush=True); assert peak<2000000'
set +e
runuser -u gabrielvisotsky -- nice -n 10 /usr/bin/python3 -u preference/clean_subspace_coverage.py --out "$out" >coverage.log 2>&1 &
coverage_pid=$!
runuser -u gabrielvisotsky -- nice -n 10 timeout --signal=TERM --kill-after=30s 25m /usr/bin/python3 -u preference/repeat_subspace_linear_heads.py --out "$out/repeated_folds" --workers 6 --repeats 3
status=$?
wait "$coverage_pid"
coverage_status=$?
printf '%s\n' "$status" > clean-exit-code
printf '%s\n' "$coverage_status" > coverage-exit-code
if test "$status" -eq 0 && test "$coverage_status" -eq 0; then
 touch clean-complete
 tar -czf repeated-results.tar.gz "$out"
 chmod a+r repeated-results.tar.gz
fi
printf 'CLEAN_RUN_EXIT %s COVERAGE_EXIT %s\n' "$status" "$coverage_status"
