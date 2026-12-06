#!/bin/bash
# E63 on Keck: the 5 network arms of ml/gnn_live.py (one per GPU, 4 at a time), trained 2020-2022, scored on 2023.
#   cd ~/storm/gnn/repo && sbatch hpc/keck/e63_net.sbatch
#SBATCH --job-name=e63-net
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=node009
#SBATCH --array=0-4%4
#SBATCH --output=logs/e63_net_%A_%a.log

echo "$(date) $(hostname) arm $SLURM_ARRAY_TASK_ID"
cd "$HOME/storm/gnn/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache STORM_ROOT=$HOME/storm/gnn/repo STORM_GNN_BUNDLE=$HOME/storm/gnn/bundle
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.gnn_live net --arm $SLURM_ARRAY_TASK_ID"
