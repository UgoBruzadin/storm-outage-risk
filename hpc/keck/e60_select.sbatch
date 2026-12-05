#!/bin/bash
# E60 select stage on Chapman's Keck cluster: the 8 fine-tuning runs left after the local pilot (25% synthetic,
# seed 0), at most 4 GPUs at once. Same settings as the pilot (ml/tabfm_finetune.py defaults: 4,000 + 1,000-row
# tables, 1 variant, column embedder frozen), so all nine runs follow the plan as fixed in docs/experiments.md.
#   cd ~/storm/repo && sbatch hpc/keck/e60_select.sbatch
#SBATCH --job-name=e60-select
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --exclude=node009                  # 2026-12-04: "unknown userid" for this account, jobs die in 1 s
#SBATCH --array=0-7%4
#SBATCH --output=logs/e60_select_%A_%a.log

RUNS=("0 0" "0.25 1" "0.5 0" "0 1" "0.25 2" "0.5 1" "0 2" "0.5 2")   # synth seed; each arm's seeds spread over waves
read -r SYNTH SEED <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
echo "$(date) $(hostname) task $SLURM_ARRAY_TASK_ID: synthetic $SYNTH, seed $SEED"

cd "$HOME/storm/repo" || exit 1
/cm/shared/apps/apptainer/1.5.2/bin/apptainer exec --nv --bind "$HOME/storm" ../pixi.sif bash -c "
  export PIXI_CACHE_DIR=$HOME/storm/.pixi-cache HF_HOME=$HOME/storm/.hf STORM_ROOT=$HOME/storm/repo STORM_AREA=usa
  pixi run --manifest-path hpc/keck/pixi.toml python -m ml.tabfm_finetune select --synth $SYNTH --seed $SEED"
