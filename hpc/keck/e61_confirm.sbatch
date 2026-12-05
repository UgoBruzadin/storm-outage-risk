#!/bin/bash
# E61 confirm on Keck: E57b's settings (pick 0) and the 5 best trials (picks 1-5), 3 new seeds each, 4 at a time.
#   cd ~/storm/gnn/repo && sbatch hpc/keck/e61_confirm.sbatch
#SBATCH --job-name=e61-confirm
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=node009
#SBATCH --array=0-5%4
#SBATCH --output=logs/e61_confirm_%A_%a.log

echo "$(date) $(hostname) pick $SLURM_ARRAY_TASK_ID"
cd "$HOME/storm/gnn/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache STORM_ROOT=$HOME/storm/gnn/repo STORM_GNN_BUNDLE=$HOME/storm/gnn/bundle
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.gnn_search confirm --pick $SLURM_ARRAY_TASK_ID"
