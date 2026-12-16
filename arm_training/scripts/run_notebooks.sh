#!/usr/bin/env bash
# Execute the experiment notebooks in order, saving outputs in place. Finished runs are skipped
# (run_experiment resumes), so it is safe to re-run after an interruption.
#   scripts/run_notebooks.sh                 # 02 03 04
#   scripts/run_notebooks.sh 01 04           # selected notebooks
# Long jobs: run it outside the editor so an IDE crash cannot kill it, e.g.
#   systemd-run --user --unit=neuronav-train -p MemoryMax=6G --working-directory="$PWD" \
#     -p StandardOutput=append:"$PWD/runs/logs/notebooks.log" -p StandardError=append:"$PWD/runs/logs/notebooks.log" \
#     scripts/run_notebooks.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-}
for v in ../.venv ../../.venv; do [[ -z $PY && -x $v/bin/python ]] && PY=$PWD/$v/bin/python; done
PY=${PY:-python3}
cd notebooks
want=("${@:-02 03 04}")      # 05 is for Kaggle, see scripts/kaggle.sh
for nb in *.ipynb; do
  id=${nb:0:2}
  [[ " ${want[*]} " == *" $id "* ]] || continue
  echo "=== ${nb%.ipynb} start $(date +%T)"
  "$PY" -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 "$nb" 2>&1 \
    | grep -v "TCP without encryption"
  echo "=== ${nb%.ipynb} end $(date +%T) exit=${PIPESTATUS[0]}"
done
