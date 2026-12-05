# Running on Grace (TAMU HPRC)

How the results were produced on Grace, and how to reproduce them there. Everything
below uses `$SCRATCH`, which Grace sets for every user; nothing needs editing.

Grace's rule: login nodes are for editing, installing, downloading and submitting.
Encoding, pruning and scoring run on compute nodes through Slurm (`srun` or `sbatch`).

## 1. Environment (login node, once)

```bash
module purge
module load Anaconda3/2025.12-2
export PIP_CACHE_DIR=$SCRATCH/pip_cache          # keep pip's cache off the 10 GB home quota
conda create -y -p $SCRATCH/envs/colbert-pruning --override-channels -c conda-forge python=3.11
PY=$SCRATCH/envs/colbert-pruning/bin/python
cd colbert-token-pruning                           # the cloned repository
$PY -m pip install --upgrade pip
$PY -m pip install --no-deps -r requirements.txt
```

- `--override-channels -c conda-forge` avoids the Anaconda `defaults` channel's
  terms-of-service prompt.
- `pip check` afterwards reports that pylate requires `fast-plaid`, `fastkmeans` and
  `ninja`. That is expected (see the comment at the top of `requirements.txt`).
- The CUDA 12.6 torch wheel bundles its own CUDA runtime; no CUDA module is needed.

## 2. Download (login node: needs internet, computes nothing)

Compute nodes should not be relied on for internet access, so fetch the dataset and
the model weights first. Keep the Hugging Face cache on scratch too:

```bash
export HF_HOME=$SCRATCH/hf_cache
export WORK_DIR=$SCRATCH/colbert-pruning-work
PYTHON=$PY bash scripts/reproduce_nfcorpus.sh download
```

## 3. Prune (GPU node)

Every `srun` on Grace needs `--ntasks` (or `--nodes`); without it, `srun` fails with
"either --ntasks, or --ntasks-per-node, or --nodes should be provided".

```bash
export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1
export WORK_DIR=$SCRATCH/colbert-pruning-work
srun --partition=gpu --gres=gpu:1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=03:00:00 \
    env PYTHON=$PY N_JOBS=8 bash scripts/reproduce_nfcorpus.sh prune
```

## 4. Select ε, import, evaluate, cross-check, figures (CPU node)

```bash
srun --partition=short --ntasks=1 --cpus-per-task=4 --mem=8G --time=02:00:00 \
    env PYTHON=$PY bash scripts/reproduce_nfcorpus.sh select import eval crosscheck figures
```

`srun` inherits the exported `WORK_DIR` and `HF_HOME`.

## Tests (CPU node)

```bash
srun --partition=short --ntasks=1 --cpus-per-task=4 --mem=8G --time=00:20:00 bash -c \
    "cd pruning && $PY -m pytest -q tests && cd ../eval && $PY -m pytest -q"
```

## Practical notes

- An interactive `srun` stops if the shell that started it dies. For long steps, run it
  inside `tmux` on the login node, or wrap the same command in an `sbatch` script.
- `/tmp` is local to each node. Keep anything a job reads (scripts, data) on `$SCRATCH`.
- GPU partition: `gpu` (A100 40 GB). CPU partitions: `short` (2 h limit), `medium` (1 day).
- Scratch is not backed up. Copy anything you need to keep elsewhere.

## Timings

**Original run: all seven keep ratios, encoding caches already on disk.**

| Step | Resources | Wall clock |
|---|---|---|
| `prune` | 1 A100, 8 CPUs | 15 min 36 s (peak memory 7.2 GB) |
| `prune` breakdown: Voronoi pruning | | 41 s |
| `prune` breakdown: APVP pruning at ε = 0.05 / 0.1 / 0.2 | | 126 / 116 / 97 s |
| `select` to `figures` | 4 CPUs | 14 min 25 s (peak memory 0.5 GB) |
| per scoring run | | 5–24 s, growing with the keep ratio; the full model takes 31 s |

**Verification run from a fresh clone: `KEEP_RATIOS=0.25`, nothing cached.**

| Step | Where | Wall clock |
|---|---|---|
| `download` | login node | 12 s |
| `prune`, including encoding from scratch | GPU node | about 6 min |
| `select` to `figures` | CPU node | 2 min 40 s |

The fresh encoding caches were byte-identical to the original run's. The 0.25 results
matched the committed `results/nfcorpus/` exactly, except the `apvp_random` baseline
(see the README's note on running a subset of keep ratios).

## HotpotQA (1M-document subset)

The HotpotQA run is too long for interactive `srun`, so `scripts/submit_hotpotqa_grace.sh`
submits it as five chained Slurm jobs. Each job starts only if the one before it
succeeded. Download first, on the login node:

```bash
export WORK_DIR=$SCRATCH/hotpotqa-work
PYTHON=$PY SUBSET=1m bash scripts/reproduce_hotpotqa.sh download   # ~2 min, 2.1 GB corpus
PYTHON=$PY SUBSET=1m bash scripts/submit_hotpotqa_grace.sh
```

Logs go to `$WORK_DIR/hotpotqa_1m/slurm/`. `SUBSET=pilot` (200 test queries, 20K documents)
runs the same chain in under 30 minutes and is a cheap end-to-end check.

**Checking the subset.** The build is deterministic (seed 0). After the `build` job, the
`id_digests` in `$WORK_DIR/data/hotpotqa_1m/manifest.json` must equal those in the
committed `results/hotpotqa_1m/subset_manifest.json`, and `ids/test.txt` and `ids/dev.txt`
must equal the committed `test_queries.txt` and `dev_queries.txt`.

**Timings and cost, 1M run** (1,900 test queries, 1,000 dev, 1,000,000 documents,
59.5M vectors):

| Job | Resources | Wall clock |
|---|---|---|
| `build` | 4 CPUs | 54 s |
| `gpu`: encode 1M documents, Voronoi + APVP at 0.25, dev only (choosing ε) | 1 A100, 16 CPUs | 86 min (Voronoi 38 min; APVP ~1.5 min per ε) |
| `gpu`: final pruning at 7 ratios, dev + test scoring, import | | about 1 h 50 min |
| `score-full`: the unpruned model | 8 CPUs, 96 GB | 5 h 34 min |
| `score`: 14 pruned runs in parallel | 8 CPUs each | 1 h 21 min (0.03) to 4 h 06 min (0.75) |
| `report`: evaluate, crosscheck, figures | 8 CPUs | about 2 min |

The whole run used about 520 SUs. An A100 hour costs about 60 SUs, a CPU core-hour 1 SU.
Eval's exact CPU scoring dominates the CPU cost. Wall clock end to end is about 13 h if
the queue is quiet.

Two things the scripts handle that a hand-run would trip over:
- Compute nodes have no internet, so the pruning stages set `HF_HUB_OFFLINE=1` and use the
  weights cached by `download`.
- `score.py` needs the unpruned model's run before it scores any pruned method, so
  `score-full` runs before the array of pruned runs.

## FiQA (full corpus)

FiQA is small enough for two Slurm jobs. Download on the login node, then submit a GPU job
and a CPU job that starts only if the GPU job succeeded. Grace's `sbatch` wrapper breaks
`--wrap`, so each job is a small script file:

```bash
export WORK_DIR=$SCRATCH/fiqa-work
PYTHON=$PY bash scripts/reproduce_fiqa.sh download        # ~1 min, 17 MB corpus

cat > fiqa_gpu.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=fiqa-gpu --partition=gpu --gres=gpu:a100:1 --cpus-per-task=16 --mem=120G --time=06:00:00 --ntasks=1
export WORK_DIR=$WORK_DIR PYTHON=$PY N_JOBS=16
bash $PWD/scripts/reproduce_fiqa.sh prune-select select prune-final import
EOS
cat > fiqa_cpu.sbatch <<EOS
#!/bin/bash
#SBATCH --job-name=fiqa-cpu --partition=medium --cpus-per-task=16 --mem=96G --time=08:00:00 --ntasks=1
export WORK_DIR=$WORK_DIR PYTHON=$PY
bash $PWD/scripts/reproduce_fiqa.sh score evaluate crosscheck figures
EOS
gpu=$(sbatch fiqa_gpu.sbatch | grep -oE '[0-9]+' | head -1)
sbatch --dependency=afterok:$gpu --kill-on-invalid-dep=yes fiqa_cpu.sbatch
```

**Timings and cost** (648 test queries, 500 dev, 57,638 documents, 7.3M vectors): the GPU
job took 21 minutes (encoding, ε selection, final pruning at 7 ratios, import) and the
CPU job 61 minutes (the unpruned model 9 minutes, the 14 pruned runs 2 to 7 minutes each,
then evaluate, crosscheck and figures). About 40 SUs in all.
