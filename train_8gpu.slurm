#!/bin/bash
#SBATCH --job-name=egoadapt-train          # 作业名
#SBATCH --comment="EgoAdapt DDP training"  # 作业描述
#SBATCH --account=p_pusersht               # 账户
#SBATCH --wckey=pusersht
#SBATCH --partition=L40                     # GPU分区
#SBATCH --nodes=1                           # 单节点
#SBATCH --ntasks=1                          # torchrun 自己拉起 8 个进程, 所以这里是 1
#SBATCH --cpus-per-task=32                  # 8 GPU × 4 dataloader 核
#SBATCH --gres=gpu:l40:8                    # 8 张 L40 (与下面 nproc_per_node 必须一致)
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/share/home/u25172/EgoAdapt_fixed
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=ALL

# ===== 环境设置 =====
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate egoadapt

GPUS_PER_NODE=8
# 防止 CPU 线程超额订阅 (每个 dataloader/进程分到的 OMP 线程)
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / GPUS_PER_NODE ))
export NCCL_DEBUG=WARN                       # NCCL 出问题时改成 INFO 看详细日志

# ===== 检查GPU =====
echo "Job started at $(date) on $(hostname)"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())"

# ===== 多卡 DDP 训练 (单节点 8 卡) =====
# --standalone: 单节点自动 rendezvous, 无需 MASTER_ADDR/PORT
# nproc_per_node 必须等于本节点 GPU 数 (= GPUS_PER_NODE)
torchrun --standalone --nnodes=1 --nproc_per_node=${GPUS_PER_NODE} \
    train_all.py --cfg configs/default.yaml

echo "Job finished at $(date)"

# ───────────────────────────────────────────────────────────────────────────
# 多节点版本 (例如 2 节点 × 8 卡 = 16 GPU): 改 #SBATCH --nodes=2,
# --ntasks-per-node=1, --gres=gpu:l40:8, 然后用 srun 启动 torchrun:
#
#   export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
#   export MASTER_PORT=29500
#   srun torchrun \
#       --nnodes=$SLURM_NNODES \
#       --nproc_per_node=${GPUS_PER_NODE} \
#       --rdzv_backend=c10d \
#       --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
#       train_all.py --cfg configs/default.yaml
# ───────────────────────────────────────────────────────────────────────────
