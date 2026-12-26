# source env.sh  -- keeps all caches and settings inside the project folder (./.cache)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export XDG_CACHE_HOME="$ROOT/.cache"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export YOLO_CONFIG_DIR="$ROOT/.cache/ultralytics"
export HF_HOME="$ROOT/.cache/huggingface"
export TORCH_HOME="$ROOT/.cache/torch"
export PYTORCH_ENABLE_MPS_FALLBACK=1
[ -f "$ROOT/.venv/bin/activate" ] && . "$ROOT/.venv/bin/activate"
