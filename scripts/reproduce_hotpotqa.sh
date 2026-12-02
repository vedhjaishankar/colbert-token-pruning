#!/usr/bin/env bash
# APVP vs Voronoi pruning on a stratified, evidence-preserving HotpotQA subset.
#
#   SUBSET=pilot bash scripts/reproduce_hotpotqa.sh                # every stage, in order
#   SUBSET=1m    bash scripts/reproduce_hotpotqa.sh prune-final    # only the named stages
#
# Stages, in order:
#   download     BEIR HotpotQA and the ColBERTv2 weights (needs internet: login node)
#   build        scripts/build_hotpotqa_subset.py -> $WORK_DIR/data/hotpotqa_<SUBSET> (CPU)
#   prune-select voronoi + apvp at eps 0.05/0.1/0.2, keep ratio 0.25 only, scored on DEV only (GPU)
#   select       pick eps by dev nDCG@10 at 0.25; reuse it at every keep ratio
#   prune-final  voronoi + apvp at the chosen eps, all keep ratios, scored on dev and test (GPU)
#   import       keep-files and embeddings into eval's formats (CPU)
#   score        eval's exact CPU scoring: full + voronoi/apvp x keep ratios
#                (set METHOD and BUDGET to run one scoring job, e.g. from a Slurm array;
#                 score full 1.0 first: score.py needs its run before scoring any pruned method)
#   evaluate     eval's metrics and paired analysis (main test: apvp vs voronoi, nDCG@10, 0.25)
#   crosscheck   eval's test nDCG@10 vs apvp's GPU scores; flags gaps over 0.002
#   figures      nDCG@10 and pair-reversal figures, evidence-coverage breakdown
#
# On Grace, scripts/submit_hotpotqa_grace.sh submits these stages as chained Slurm jobs.
#
# Settings (environment variables):
#   SUBSET       pilot (200 test, 100 dev, 20K docs) or 1m (1,900 test, 1,000 dev, 1M docs)
#   WORK_DIR     where data and outputs go               default: $SCRATCH/hotpotqa-work
#   KEEP_RATIOS  keep ratios for prune-final and score   default: 0.03 0.05 0.1 0.15 0.25 0.5 0.75
#   PYTHON, DEVICE, N_JOBS as in reproduce_nfcorpus.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBSET="${SUBSET:?set SUBSET=pilot or SUBSET=1m}"
case "$SUBSET" in
    pilot) N_TEST=200;  N_DEV=100;  N_DOCS=20000;   EV_TOL=1.0; LABEL="HotpotQA pilot" ;;
    1m)    N_TEST=1900; N_DEV=1000; N_DOCS=1000000; EV_TOL=0.5; LABEL="HotpotQA 1M" ;;
    *) echo "SUBSET must be pilot or 1m" >&2; exit 2 ;;
esac
NAME="hotpotqa_$SUBSET"
WORK_DIR="${WORK_DIR:-${SCRATCH:?}/hotpotqa-work}"
mkdir -p "$WORK_DIR"
export WORK_DIR="$(cd "$WORK_DIR" && pwd)"
PYTHON="${PYTHON:-python}"
KEEP_RATIOS="${KEEP_RATIOS:-0.03 0.05 0.1 0.15 0.25 0.5 0.75}"
N_JOBS="${N_JOBS:-8}"
EPSILONS="0.05 0.1 0.2"
SELECT_RATIO="0.25"
DELTA="0.05"
SEED=0
CONFIG="configs/$NAME.yaml"   # relative to eval/
RATIOS="$("$PYTHON" -c 'import sys; print(" ".join(str(float(r)) for r in sys.argv[1:]))' $KEEP_RATIOS)"
SELECT_OUT="$WORK_DIR/$NAME/apvp_select"
APVP_OUT="$WORK_DIR/$NAME/apvp_out"
CACHE="$WORK_DIR/$NAME/cache"
CHOICES="$WORK_DIR/$NAME/epsilon_choices.json"

banner() { echo; echo "=== [$NAME] $* ($(date +%T))"; }

apvp_run() {  # shared settings for both pruning runs; extra args follow
    cd "$REPO/pruning"
    # compute nodes have no internet; the weights were cached by the download stage
    HF_HUB_OFFLINE=1 "$PYTHON" -m apvp.run --dataset "$NAME" --data-dir "$WORK_DIR/data" --cache-dir "$CACHE" \
        --methods voronoi apvp --deltas "$DELTA" --k 3 --n-dirs 10000 --seed "$SEED" \
        --n-jobs "$N_JOBS" ${DEVICE:+--device "$DEVICE"} "$@"
}

stage_download() {
    banner "download"
    cd "$REPO/pruning"
    "$PYTHON" -c "import sys; from apvp.data import download_beir; print(download_beir('hotpotqa', sys.argv[1]))" "$WORK_DIR/data"
    "$PYTHON" -c "from huggingface_hub import snapshot_download; print(snapshot_download('lightonai/colbertv2.0'))"
}

stage_build() {
    banner "build subset: $N_TEST test, $N_DEV dev, $N_DOCS docs, seed $SEED"
    "$PYTHON" "$REPO/scripts/build_hotpotqa_subset.py" "$WORK_DIR/data/hotpotqa" "$WORK_DIR/data/$NAME" \
        --n-test "$N_TEST" --n-dev "$N_DEV" --n-docs "$N_DOCS" --seed "$SEED" --ev-tol "$EV_TOL"
}

stage_prune-select() {
    banner "prune for eps selection: keep ratio $SELECT_RATIO, eps $EPSILONS, dev only"
    # shellcheck disable=SC2086
    apvp_run --out "$SELECT_OUT" --keep-ratios "$SELECT_RATIO" --eps $EPSILONS --eval-splits dev
}

stage_select() {
    banner "select eps on dev at $SELECT_RATIO, reuse at every ratio"
    "$PYTHON" "$REPO/scripts/select_epsilon.py" "$SELECT_OUT" "$WORK_DIR/$NAME/epsilon_choice_select.json" \
        "$WORK_DIR/$NAME/epsilon_selection.md" "$LABEL"
    "$PYTHON" - "$WORK_DIR/$NAME/epsilon_choice_select.json" "$CHOICES" "$SELECT_RATIO" $RATIOS <<'EOF'
import json, sys
src, dst, sel, *ratios = sys.argv[1:]
choice = json.load(open(src))[str(float(sel))]
json.dump({r: {**choice, "selected_at": float(sel)} for r in ratios}, open(dst, "w"), indent=1, sort_keys=True)
print(f"eps {choice['eps']} (dev nDCG@10 {choice['dev_ndcg@10']:.4f} at {sel}) -> all ratios")
EOF
}

chosen_eps() { "$PYTHON" -c 'import json, sys; print(next(iter(json.load(open(sys.argv[1])).values()))["eps"])' "$CHOICES"; }

stage_prune-final() {
    local eps; eps="$(chosen_eps)"
    banner "prune: keep ratios $RATIOS, eps $eps, dev + test"
    # shellcheck disable=SC2086
    apvp_run --out "$APVP_OUT" --keep-ratios $RATIOS --eps "$eps" --eval-splits dev test
}

stage_import() {
    banner "import into eval"
    local src="$APVP_OUT/keeps/$NAME" dst="$WORK_DIR/keeps/$NAME"
    for b in $RATIOS; do
        for m in voronoi apvp; do   # one eps in prune-final, so apvp's keep-files are named plain "apvp"
            mkdir -p "$dst/$m"
            cp "$src/$m/$b.jsonl" "$dst/$m/$b.jsonl"
        done
    done
    cd "$REPO/eval"
    # prune-select and prune-final each cache their own query set; prune-final ran last and
    # wrote query_ids.json, so its cache is the newest (export_apvp checks the row count)
    local qcache; qcache="$(ls -t "$CACHE"/queries_*.npy | head -1)"
    "$PYTHON" adapters/export_apvp.py --cache-dir "$CACHE" --out "$WORK_DIR/embeddings/$NAME" \
        --queries-cache "$qcache"
    "$PYTHON" scripts/check_embeddings.py --config "$CONFIG"
    # only the unpruned reference: the other baselines in make_baselines.py are not scored here
    "$PYTHON" - "$CONFIG" <<'EOF'
import sys
from pathlib import Path
from evalkit.analysis import FULL_BUDGET, FULL_METHOD
from evalkit.config import load_config_or_exit
from evalkit.embeddings import load_embeddings
from evalkit.keepfiles import write_keep_file
from make_baselines import full_keeps
config = load_config_or_exit(Path(sys.argv[1]))
emb = load_embeddings(config.paths.embeddings)
path = config.keep_file(FULL_METHOD, FULL_BUDGET)
write_keep_file(path, full_keeps(emb), emb.doc_ids)
print(f"wrote {path}")
EOF
}

stage_score() {
    cd "$REPO/eval"
    if [ -n "${METHOD:-}" ]; then
        banner "score $METHOD at ${BUDGET:?set BUDGET with METHOD}"
        "$PYTHON" score.py --config "$CONFIG" --method "$METHOD" --budget "$BUDGET"
        return
    fi
    banner "score: full + voronoi/apvp at $RATIOS"
    "$PYTHON" score.py --config "$CONFIG" --method full --budget 1.0
    for b in $RATIOS; do
        for m in voronoi apvp; do
            "$PYTHON" score.py --config "$CONFIG" --method "$m" --budget "$b"
        done
    done
}

stage_evaluate() {
    banner "evaluate + analyze"
    cd "$REPO/eval"
    "$PYTHON" evaluate.py --config "$CONFIG"
    "$PYTHON" analyze.py --config "$CONFIG"
}

stage_crosscheck() {
    banner "cross-check against apvp's own test nDCG@10"
    "$PYTHON" "$REPO/scripts/crosscheck_apvp.py" "$APVP_OUT" "$WORK_DIR/results/$NAME" \
        "$WORK_DIR/data/$NAME/splits/test_queries.txt" "$CHOICES" "$WORK_DIR/$NAME/crosscheck.md"
}

stage_figures() {
    banner "figures and evidence-coverage breakdown"
    "$PYTHON" "$REPO/scripts/make_report.py" --config "$REPO/eval/$CONFIG" --label "$LABEL" \
        --apvp-per-query "$APVP_OUT/per_query.npz" --out-dir "$WORK_DIR/results/$NAME"
}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
    STAGES=(download build prune-select select prune-final import score evaluate crosscheck figures)
fi
for stage in "${STAGES[@]}"; do
    case "$stage" in
        download|build|prune-select|select|prune-final|import|score|evaluate|crosscheck|figures) "stage_$stage" ;;
        *) echo "unknown stage: $stage" >&2; exit 2 ;;
    esac
done
echo
echo "done. Outputs are in $WORK_DIR ($NAME)"
