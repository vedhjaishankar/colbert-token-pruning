#!/usr/bin/env bash
# Submit the HotpotQA run (scripts/reproduce_hotpotqa.sh) on Grace as chained Slurm jobs.
# Run the download stage on the login node first (compute nodes have no internet):
#
#   PYTHON=$SCRATCH/envs/colbert-pruning/bin/python SUBSET=1m bash scripts/reproduce_hotpotqa.sh download
#   PYTHON=$SCRATCH/envs/colbert-pruning/bin/python SUBSET=1m bash scripts/submit_hotpotqa_grace.sh
#
# Jobs, each starting only if the one before it succeeded:
#   build       short, CPU     subset build                                   (1M: ~1 min)
#   gpu         gpu, 1 A100    prune-select, select, prune-final, import      (1M: ~3.3 h)
#   score-full  medium, CPU    eval's exact scoring of the unpruned model     (1M: ~5.5 h)
#   score       medium, CPU    array of 14: voronoi and apvp x 7 keep ratios  (1M: 1.3-4.1 h each)
#   report      short, CPU     evaluate, crosscheck, figures                  (1M: ~2 min)
# score.py needs the unpruned run before it scores any pruned method, so score-full goes first.
# Slurm logs go to $WORK_DIR/hotpotqa_<SUBSET>/slurm/. The 1M run used about 520 SUs.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBSET="${SUBSET:?set SUBSET=pilot or SUBSET=1m}"
PYTHON="${PYTHON:?set PYTHON to the interpreter with requirements.txt installed}"
WORK_DIR="${WORK_DIR:-${SCRATCH:?}/hotpotqa-work}"
LOGS="$WORK_DIR/hotpotqa_$SUBSET/slurm"
mkdir -p "$LOGS"
RUN="cd '$REPO' && export SUBSET='$SUBSET' PYTHON='$PYTHON' WORK_DIR='$WORK_DIR' && bash scripts/reproduce_hotpotqa.sh"

submit() {  # submit <name> <dependency or ""> <sbatch options...> -- <command>
    # Grace's sbatch is a wrapper that re-splits its arguments on spaces, so --wrap
    # can't be used: each job's command goes into a small script file instead.
    local name="$1" dep="$2"; shift 2
    local opts=()
    while [ "$1" != "--" ]; do opts+=("$1"); shift; done
    shift
    local script="$LOGS/$name.sbatch"
    printf '#!/bin/bash\nset -euo pipefail\n%s\n' "$*" > "$script"
    sbatch --parsable --job-name="hq-$SUBSET-$name" --ntasks=1 --output="$LOGS/$name-%A_%a.log" \
        ${dep:+--dependency=afterok:$dep --kill-on-invalid-dep=yes} "${opts[@]}" "$script" \
        | grep -oE '^[0-9]+' | head -1
}

build=$(submit build "" --partition=short --cpus-per-task=4 --mem=64G --time=01:30:00 -- "$RUN build")
gpu=$(submit gpu "$build" --partition=gpu --gres=gpu:a100:1 --cpus-per-task=16 --mem=200G \
    --time=20:00:00 -- "export N_JOBS=16 && $RUN prune-select select prune-final import")
full=$(submit score-full "$gpu" --partition=medium --cpus-per-task=8 --mem=96G --time=16:00:00 \
    -- "export METHOD=full BUDGET=1.0 && $RUN score")
# array task -> (method, keep ratio): 1-7 voronoi, 8-14 apvp, at 0.03 ... 0.75 in order.
PICK='i=$((SLURM_ARRAY_TASK_ID - 1)); METHOD=voronoi; if [ $i -ge 7 ]; then METHOD=apvp; i=$((i - 7)); fi;'
PICK="$PICK"' BUDGET=$(echo 0.03 0.05 0.1 0.15 0.25 0.5 0.75 | cut -d" " -f$((i + 1))); export METHOD BUDGET'
score=$(submit score "$full" --partition=medium --cpus-per-task=8 --mem=96G --time=16:00:00 \
    --array=1-14 -- "$PICK && $RUN score")
report=$(submit report "$score" --partition=short --cpus-per-task=8 --mem=64G --time=01:30:00 \
    -- "$RUN evaluate crosscheck figures")

echo "submitted: build=$build gpu=$gpu score-full=$full score=$score report=$report"
echo "logs: $LOGS"
