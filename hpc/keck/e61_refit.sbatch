#!/bin/bash
# E61 refit on Keck: the confirm summary's best setting trained on 2020-2023, seeds 0-2, for the 2024 check.
#   cd ~/storm/gnn/repo && sbatch hpc/keck/e61_refit.sbatch
#SBATCH --job-name=e61-refit
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=node009
#SBATCH --output=logs/e61_refit_%j.log

echo "$(date) $(hostname) refit"
cd "$HOME/storm/gnn/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache STORM_ROOT=$HOME/storm/gnn/repo STORM_GNN_BUNDLE=$HOME/storm/gnn/bundle
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.gnn_search refit"
