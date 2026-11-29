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

## Timings from the original run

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
