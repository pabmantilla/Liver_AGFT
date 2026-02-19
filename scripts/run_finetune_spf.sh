#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=agft_spf
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/agft_spf_%j.out
#SBATCH --error=slurm_logs/agft_spf_%j.err

PROJ_DIR=/grid/wsbs/home_norepl/pmantill/Liver_AGFT
cd "$PROJ_DIR"
mkdir -p slurm_logs

source "$PROJ_DIR/.alpha_genome_venv/bin/activate"
module load cuda12.3/toolkit/12.3.2
module load alphagenome/v1

# Add pip-installed NVIDIA libs to LD_LIBRARY_PATH so JAX's CUDA plugin can find them
NVIDIA_LIBS="$PROJ_DIR/.alpha_genome_venv/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$NVIDIA_LIBS/cusparse/lib:$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cusolver/lib:$NVIDIA_LIBS/cufft/lib:$NVIDIA_LIBS/cudnn/lib:$NVIDIA_LIBS/cuda_cupti/lib:$NVIDIA_LIBS/cuda_runtime/lib:$NVIDIA_LIBS/nvjitlink/lib:$NVIDIA_LIBS/nccl/lib:$LD_LIBRARY_PATH"
export PYTHONUNBUFFERED=1

echo "=============================================="
echo "AlphaGenome FT: logFC_SPF (Encoder-Only Head)"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURM_NODELIST"
echo "GPU:       $CUDA_VISIBLE_DEVICES"
echo "Args:      $@"
echo "Start:     $(date)"
echo "=============================================="

python3 "$PROJ_DIR/scripts/finetune_logfc_spf.py" "$@"

echo ""
echo "Done: $(date)"
