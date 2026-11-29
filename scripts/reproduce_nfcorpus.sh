#!/usr/bin/env bash
# Reproduce the NFCorpus results end to end, from data download to figures.
#
#   bash scripts/reproduce_nfcorpus.sh                 # every stage, in order
#   bash scripts/reproduce_nfcorpus.sh prune select    # only the named stages
#
# Stages, in order:
#   download    BEIR NFCorpus, the ColBERTv2 weights, and the query split files (needs internet)
#   prune       encode + prune every method with pruning/apvp, score dev and test (GPU advised)
#   select      choose APVP's eps per keep ratio from dev nDCG@10 only
#   import      convert apvp's caches to eval's embeddings; copy keep-files (chosen eps for apvp)
#   eval        baselines, scoring, evaluation and paired analysis (CPU)
#   crosscheck  compare eval's test nDCG@10 with apvp's own; flags gaps over 0.002
#   figures     figures and the evidence-coverage table
#
# Settings (environment variables):
#   WORK_DIR     where all data and outputs go          default: <repo>/work
#   KEEP_RATIOS  keep ratios to run                     default: 0.03 0.05 0.1 0.15 0.25 0.5 0.75
#   PYTHON       interpreter with requirements.txt      default: python
#   DEVICE       torch device for encoding              default: apvp's choice (cuda if available)
#   N_JOBS       parallel pruning processes             default: 8
# Use a fresh WORK_DIR for each full reproduction: evaluate.py only adds runs it has not seen.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO/work}"
mkdir -p "$WORK_DIR"
export WORK_DIR="$(cd "$WORK_DIR" && pwd)"   # absolute: stages run from different folders
PYTHON="${PYTHON:-python}"
KEEP_RATIOS="${KEEP_RATIOS:-0.03 0.05 0.1 0.15 0.25 0.5 0.75}"
N_JOBS="${N_JOBS:-8}"
EPSILONS="0.05 0.1 0.2"
DELTA="0.05"
CONFIG="configs/nfcorpus.yaml"   # relative to eval/
# Keep-file names use Python's float formatting ("0.1", "0.25"), so normalise the ratios.
RATIOS="$("$PYTHON" -c 'import sys; print(" ".join(str(float(r)) for r in sys.argv[1:]))' $KEEP_RATIOS)"
APVP_OUT="$WORK_DIR/apvp_out"
CHOICES="$WORK_DIR/epsilon_choices.json"

banner() { echo; echo "=== $* ($(date +%T))"; }

stage_download() {
    banner "download"
    cd "$REPO/pruning"
    "$PYTHON" -c "import sys; from apvp.data import download_beir; print(download_beir('nfcorpus', sys.argv[1]))" "$WORK_DIR/data"
    "$PYTHON" -c "from huggingface_hub import snapshot_download; print(snapshot_download('lightonai/colbertv2.0'))"
    "$PYTHON" "$REPO/scripts/make_splits.py" "$WORK_DIR/data/nfcorpus" "$WORK_DIR/splits/nfcorpus"
}

stage_prune() {
    banner "prune: keep ratios $RATIOS"
    cd "$REPO/pruning"
    # shellcheck disable=SC2086  # ratio and eps lists are meant to split into arguments
    "$PYTHON" -m apvp.run --dataset nfcorpus --data-dir "$WORK_DIR/data" \
        --cache-dir "$WORK_DIR/cache" --out "$APVP_OUT" \
        --keep-ratios $RATIOS --methods first idf random pool voronoi apvp \
        --eps $EPSILONS --deltas "$DELTA" --k 3 --n-dirs 10000 --seed 0 \
        --eval-splits dev test --n-jobs "$N_JOBS" ${DEVICE:+--device "$DEVICE"}
}

stage_select() {
    banner "select eps on dev"
    "$PYTHON" "$REPO/scripts/select_epsilon.py" "$APVP_OUT" "$CHOICES" "$WORK_DIR/epsilon_selection.md"
}

stage_import() {
    banner "import apvp outputs into eval"
    local src="$APVP_OUT/keeps/nfcorpus" dst="$WORK_DIR/keeps/nfcorpus"
    for b in $RATIOS; do
        mkdir -p "$dst/voronoi" "$dst/apvp"
        cp "$src/voronoi/$b.jsonl" "$dst/voronoi/$b.jsonl"
        # apvp's own baselines get an apvp_ prefix: eval's make_baselines.py writes its own idf.
        for m in first idf random; do
            mkdir -p "$dst/apvp_$m"
            cp "$src/$m/$b.jsonl" "$dst/apvp_$m/$b.jsonl"
        done
        eps="$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["eps"])' "$CHOICES" "$b")"
        cp "$src/apvp_eps${eps}_delta${DELTA}/$b.jsonl" "$dst/apvp/$b.jsonl"
        echo "  apvp $b <- eps $eps (chosen on dev)"
    done
    cd "$REPO/eval"
    "$PYTHON" adapters/export_apvp.py --cache-dir "$WORK_DIR/cache" --out "$WORK_DIR/embeddings/nfcorpus"
    "$PYTHON" scripts/check_embeddings.py --config "$CONFIG"
}

stage_eval() {
    banner "eval"
    cd "$REPO/eval"
    "$PYTHON" make_baselines.py --config "$CONFIG"
    "$PYTHON" score.py --config "$CONFIG" --method full --budget 1.0
    for b in $RATIOS; do
        for m in voronoi apvp apvp_first apvp_idf apvp_random first_k idf random_s0 random_s1 random_s2; do
            "$PYTHON" score.py --config "$CONFIG" --method "$m" --budget "$b"
        done
    done
    "$PYTHON" evaluate.py --config "$CONFIG"
    "$PYTHON" analyze.py --config "$CONFIG"
}

stage_crosscheck() {
    banner "cross-check against apvp's own test nDCG@10"
    "$PYTHON" "$REPO/scripts/crosscheck_apvp.py" "$APVP_OUT" "$WORK_DIR/results/nfcorpus" \
        "$WORK_DIR/splits/nfcorpus/test_queries.txt" "$CHOICES" "$WORK_DIR/crosscheck.md"
}

stage_figures() {
    banner "figures"
    "$PYTHON" "$REPO/scripts/make_report.py" --config "$REPO/eval/$CONFIG" \
        --apvp-per-query "$APVP_OUT/per_query.npz" --out-dir "$WORK_DIR/results/nfcorpus"
}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
    STAGES=(download prune select import eval crosscheck figures)
fi
for stage in "${STAGES[@]}"; do
    case "$stage" in
        download|prune|select|import|eval|crosscheck|figures) "stage_$stage" ;;
        *) echo "unknown stage: $stage" >&2; exit 2 ;;
    esac
done
echo
echo "done. Outputs are in $WORK_DIR (results: $WORK_DIR/results/nfcorpus)"
