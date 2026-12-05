#!/bin/bash
# E61 search on Chapman's Keck cluster: 4 workers (one GPU each) add trials to one shared Optuna study until it has
# 40 finished ones (ml/gnn_search.py). Resubmit to continue: the study is kept in data/cache/gnn/search/.
#   cd ~/storm/gnn/repo && sbatch hpc/keck/e61_search.sbatch
#SBATCH --job-name=e61-search
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=node009                  # 2026-12-04: "unknown userid" for this account, jobs die in 1 s
#SBATCH --array=0-3%4
#SBATCH --output=logs/e61_search_%A_%a.log

echo "$(date) $(hostname) worker $SLURM_ARRAY_TASK_ID"
cd "$HOME/storm/gnn/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache STORM_ROOT=$HOME/storm/gnn/repo STORM_GNN_BUNDLE=$HOME/storm/gnn/bundle
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.gnn_search search --trials 15 --total 40"
