#!/bin/bash
# E60: score the three fine-tuned TabICL setups (3 seeds each) on 2024, next to the shipped TabICL arm.
#   cd ~/storm/repo && sbatch hpc/keck/e60_score2024.sbatch
#SBATCH --job-name=e60-score
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=node009                  # 2026-12-04: "unknown userid" for this account
#SBATCH --output=logs/e60_score2024_%j.log

echo "$(date) $(hostname)"
cd "$HOME/storm/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache HF_HOME=$HOME/storm/.hf STORM_ROOT=$HOME/storm/repo STORM_AREA=usa
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.tabfm select --arms \
    'TabICL, 20k context, 10% outages' \
    'TabICL fine-tuned, 0% synthetic' 'TabICL fine-tuned, 25% synthetic' 'TabICL fine-tuned, 50% synthetic'"
