#!/bin/bash
# Multi-node ImageNet MAE pretraining on the IOE Slurm cluster.
#
# One Slurm task per GPU (so uneven nodes work: node1 has 1 A100, node2 and
# node3 have 2). Default: all 3 A100 nodes = 5 GPUs.
#
#   cd ~/Codes/improved-vision-encoders
#   sbatch runs/ioe_imagenet.sbatch                        # full run, defaults below
#   sbatch runs/ioe_imagenet.sbatch --max_steps 200        # smoke test
#   sbatch -N2 -n4 runs/ioe_imagenet.sbatch                # node2+node3 only
#   sbatch -J name runs/ioe_imagenet.sbatch --lr 1e-4 ...  # extra args override defaults
#
# Tracking: MLflow (http://10.192.30.64:5000, experiment improved-vision-encoders);
# the run name defaults to the Slurm job name (-J); pass --run_name '' to turn
# it off, or --notes "..." to add to the run description.
#
# Data: /scratch is NFS and slow for many small files, so each node unpacks
# /scratch/$USER/imagenet-540k-1k.tar onto its local NVMe (/tmp) once; later
# jobs on the same node reuse it. Checkpoints go to /scratch (home is 50 GB).
# Logs: logs/<job name>-<job id>.out. Max walltime is 24 h.
#
# V100 (node8, partition V100/all_gpu) has no bf16, and pretrain.py uses bf16
# autocast, so keep this on the A100 partition.
#SBATCH -J ive-imagenet
#SBATCH -A general
#SBATCH -p A100
#SBATCH -N 3
#SBATCH --ntasks=5
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=14
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail

REPO=$HOME/Codes/improved-vision-encoders
# Env dl: Python 3.12, torch 2.13+cu129 (driver is CUDA 12.8; this build runs
# on it), built with uv. Not rl: its torch 2.7.1 has no grouped_mm and its
# compiler crashes on this model.
PY=$HOME/miniconda3/envs/dl/bin/python
TAR=/scratch/$USER/imagenet-540k-1k.tar
LOCAL=/tmp/$USER/ive_data
DATA=$LOCAL/imagenet-540k-1k
OUT=/scratch/$USER/ive/runs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}

cd "$REPO"
mkdir -p logs "$OUT"
# node1 has no git binary, so read the commit from .git.
COMMIT=$("$PY" -c "from tracking import git_commit; print(git_commit()[:7])")
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $SLURM_NTASKS tasks," \
     "commit $COMMIT, $(date -u '+%F %T UTC')"

# 1. Stage the dataset on every node (one task per node).
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c "
  if [ ! -f $DATA/.complete ] || [ $TAR -nt $DATA/.complete ]; then
    rm -rf $DATA && mkdir -p $LOCAL && tar -xf $TAR -C $LOCAL && touch $DATA/.complete
    echo \"\$(hostname): unpacked dataset in \$SECONDS s\"
  else
    echo \"\$(hostname): dataset already on local disk\"
  fi"

# 2. Train: every task is one DDP rank; Accelerate reads the env:// variables.
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ib0 has no IP address, so NCCL's socket bootstrap uses eth1 (1 GbE); the
# gradient traffic itself still goes over InfiniBand verbs (mlx5_0). Checked
# 2026-11-28: "NET/IB : Using [0]mlx5_0", 1 GiB bf16 all_reduce over 5 GPUs
# ~446 ms (~3.9 GB/s bus bandwidth).
export NCCL_SOCKET_IFNAME=eth1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor

# --gpu-bind=none: each task sees all of its node's GPUs and picks
# cuda:LOCAL_RANK, which is what Accelerate expects.
srun --gpu-bind=none --kill-on-bad-exit=1 bash -c '
  export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
  exec "$0" "$@"' \
  "$PY" pretrain.py \
    --data_dir "$DATA" --image_size 224 --n_classes 1000 \
    --batch_size 512 --n_workers 12 --lr 2e-4 --probe_lr 6e-3 \
    --num_epochs 100 --warmup_epochs 10 --last_decay_epoch 90 \
    --log_interval 20 --save_interval 10 \
    --save_dir "$OUT/models" --output_dir "$OUT/outputs" \
    --run_name "$SLURM_JOB_NAME" \
    "$@"
