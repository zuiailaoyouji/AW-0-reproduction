# Source this file before installing or running this isolated evaluation.
export WAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="$WAM_ROOT/envs/wam-eval"
export PATH="$WAM_ROOT/envs/wam-eval/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$WAM_ROOT/tmp"
export UV_CACHE_DIR="$WAM_ROOT/cache/uv"
export PIP_CACHE_DIR="$WAM_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$WAM_ROOT/cache/conda"
export XDG_CACHE_HOME="$WAM_ROOT/cache/xdg"
export XDG_CONFIG_HOME="$WAM_ROOT/cache/config"
export XDG_DATA_HOME="$WAM_ROOT/cache/data"
export HF_HOME="$WAM_ROOT/cache/huggingface"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_DISABLE_XET=1
export TORCH_HOME="$WAM_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$WAM_ROOT/cache/torch_extensions"
export CUDA_CACHE_PATH="$WAM_ROOT/cache/cuda"
export __GL_SHADER_DISK_CACHE_PATH="$WAM_ROOT/cache/nvidia_shader"
export TRITON_CACHE_DIR="$WAM_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$WAM_ROOT/cache/torchinductor"
export MODELSCOPE_CACHE="$WAM_ROOT/cache/modelscope"
export NUMBA_CACHE_DIR="$WAM_ROOT/cache/numba"
export MPLCONFIGDIR="$WAM_ROOT/cache/matplotlib"
export WANDB_DIR="$WAM_ROOT/logs/wandb"
export WANDB_CACHE_DIR="$WAM_ROOT/cache/wandb"
export WANDB_CONFIG_DIR="$WAM_ROOT/cache/wandb_config"
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export NUMEXPR_MAX_THREADS=4 MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1
export UV_CONCURRENT_INSTALLS=2
export AGENTICWAM_DEPLOY_DTYPE=bf16 AGENTICWAM_TEXT_OFFLOAD=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$WAM_ROOT/cache" "$WAM_ROOT/logs" "$WAM_ROOT/outputs"
