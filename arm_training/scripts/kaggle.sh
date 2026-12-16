#!/usr/bin/env bash
# Run the notebooks of this folder on Kaggle GPUs with the kaggle CLI.
#
#   scripts/kaggle.sh push   <job-dir> [--smoke]   upload the job's notebook and start it
#   scripts/kaggle.sh status <job-dir> [--smoke]
#   scripts/kaggle.sh wait   <job-dir> [--smoke]   block until the job has finished (or failed)
#   scripts/kaggle.sh output <job-dir> [--smoke]   download log + outputs to runs/kaggle/<job-name>/
#   scripts/kaggle.sh data   <account>             create/update the private datasets the jobs read:
#        <account>/bci-iv-2a-gdf   BCI IV 2a GDF files + official true labels (from NEURONAV_DATA)
#        <account>/neuronav-arm-training-code   snapshot of this folder + finished runs/, for resuming
#
# <job-dir> is a folder under kaggle/ with a kernel-metadata.json. Its "id" names the Kaggle account
# (<account>/<slug>) and its "notebook" field names the repo notebook copied in at push time, so the
# repo keeps one copy of each notebook. "bundle" lists source files to ship inside it.
# Tokens: ~/.kaggle/access_token_<account> if present, else ~/.kaggle/access_token.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE=${KAGGLE:-}
for v in ../.venv ../../.venv; do [[ -z $KAGGLE && -x $v/bin/kaggle ]] && KAGGLE=$v/bin/kaggle; done
KAGGLE=${KAGGLE:-kaggle}
cmd=${1:-}; arg=${2:-}; smoke=${3:-}

use_account() {
  local f=~/.kaggle/access_token_$1
  if [[ -f $f ]]; then KAGGLE_API_TOKEN=$(cat "$f"); export KAGGLE_API_TOKEN; fi
}

if [[ $cmd == data ]]; then
  account=$arg; use_account "$account"
  data=$(realpath "${NEURONAV_DATA:-../data/eeg/bci_competition_iv_2a}")
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

  # 1. dataset: flat folder of A0xT/E.gdf + A0xT/E.mat (true labels); only created once
  if ! $KAGGLE datasets status "$account/bci-iv-2a-gdf" >/dev/null 2>&1; then
    mkdir "$tmp/data"
    ln -s "$data"/BCICIV_2a_gdf/*.gdf "$data"/true_labels/*.mat "$tmp/data/"
    printf '{"title": "BCI IV 2a GDF + true labels", "id": "%s/bci-iv-2a-gdf", "licenses": [{"name": "other"}]}\n' \
      "$account" > "$tmp/data/dataset-metadata.json"
    $KAGGLE datasets create -p "$tmp/data"
  fi

  # 2. code snapshot: this folder + finished runs (not Kaggle downloads, cache or logs)
  mkdir "$tmp/code"
  tar -czf "$tmp/code/arm_training.tar.gz" --exclude=__pycache__ --exclude=.pytest_cache --exclude=arm_training/cache \
    --exclude=arm_training/runs/kaggle --exclude=arm_training/runs/logs -C .. arm_training
  printf '{"title": "neuronav arm training code", "id": "%s/neuronav-arm-training-code", "licenses": [{"name": "other"}]}\n' \
    "$account" > "$tmp/code/dataset-metadata.json"
  if $KAGGLE datasets status "$account/neuronav-arm-training-code" >/dev/null 2>&1; then
    $KAGGLE datasets version -p "$tmp/code" -m "$(date +%F_%H%M)"
  else
    $KAGGLE datasets create -p "$tmp/code"
  fi
  exit 0
fi

dir=$arg
[[ -f $dir/kernel-metadata.json ]] || { echo "usage: $0 push|status|output <job-dir> [--smoke] | data <account>"; exit 2; }
id=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/kernel-metadata.json'))['id'])" "$dir")
[[ $smoke == --smoke ]] && id="$id-smoke"
use_account "${id%%/*}"

case $cmd in
  push)
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    python3 - "$dir" "$tmp" "$smoke" <<'PY'
import json, sys
src, dst, smoke = sys.argv[1], sys.argv[2], sys.argv[3] == "--smoke"
meta = json.load(open(f"{src}/kernel-metadata.json"))
nb = json.load(open(meta.pop("notebook")))
env = meta.pop("env", {})          # job-specific settings, set before the notebook's own cells
if env:
    nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())})
bundle = meta.pop("bundle", [])    # local source files the notebook imports, unpacked into /kaggle/working
if bundle:
    files = {f: open(f).read() for f in bundle}
    nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": "from pathlib import Path\nfor f, text in " + repr(files) + ".items():\n"
                           "    p = Path('/kaggle/working') / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)"})
if smoke:
    meta["id"] += "-smoke"; meta["title"] += "-smoke"
    nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": 'import os\nos.environ["NEURONAV_SMOKE"] = "1"   # smoke test'})
json.dump(meta, open(f"{dst}/kernel-metadata.json", "w"), indent=1)
json.dump(nb, open(f"{dst}/{meta['code_file']}", "w"), indent=1)
PY
    $KAGGLE kernels push -p "$tmp" ;;
  status) $KAGGLE kernels status "$id" ;;
  wait)   # poll every 5 min until the job really ends; network errors are retried, not mistaken for the end
    while true; do
      st=$($KAGGLE kernels status "$id" 2>&1 | grep -oE 'KernelWorkerStatus\.[A-Z_]+' || true)
      echo "$(date +%H:%M) ${st:-no answer (network?)}"
      case $st in *COMPLETE|*ERROR|*CANCEL*) break ;; esac
      sleep 300
    done ;;
  output)
    out="runs/kaggle/${id#*/}"; mkdir -p "$out"
    $KAGGLE kernels output "$id" -p "$out" ;;
  *) echo "usage: $0 push|status|output <job-dir> [--smoke] | data <account>"; exit 2 ;;
esac
