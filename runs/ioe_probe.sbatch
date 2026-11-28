#!/bin/bash
# Frozen-feature linear probe (eval_probe.py) on one IOE A100.
#
#   cd ~/Codes/improved-vision-encoders
#   sbatch -w node1 runs/ioe_probe.sbatch --ckpt /scratch/$USER/ive/runs/<run>/models/checkpoint_final \
#                                         [--ckpt <another>] [eval_probe.py flags]
#
# node1 has a single GPU, so probing there leaves node2/node3 free. Results
# go to logs/<job name>-<job id>.out and into each checkpoint's MLflow run
# (linprobe/* metrics) when <save_dir>/mlflow_run_id exists.
#SBATCH -J ive-probe
#SBATCH -A general
#SBATCH -p A100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail

REPO=$HOME/Codes/improved-vision-encoders
PY=$HOME/miniconda3/envs/dl/bin/python
TAR=/scratch/$USER/imagenet-540k-1k.tar
LOCAL=/tmp/$USER/ive_data
DATA=$LOCAL/imagenet-540k-1k

cd "$REPO"
mkdir -p logs
echo "job $SLURM_JOB_ID on $(hostname), $(date -u '+%F %T UTC')"
if [ ! -f "$DATA/.complete" ] || [ "$TAR" -nt "$DATA/.complete" ]; then
  rm -rf "$DATA" && mkdir -p "$LOCAL" && tar -xf "$TAR" -C "$LOCAL" && touch "$DATA/.complete"
  echo "unpacked dataset in $SECONDS s"
fi
export OMP_NUM_THREADS=8
"$PY" eval_probe.py --data_dir "$DATA" --n_workers 24 --compile "$@"
