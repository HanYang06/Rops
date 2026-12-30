#!/usr/bin/env bash
# 复用训练镜像中的 Python，由 uv 自动选择 PyTorch 加速后端。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${ROPS_TORCH_BACKEND:-auto}"

if [[ -n "${ROPS_PYTHON:-}" ]]; then
  TARGET_PYTHON="$ROPS_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  TARGET_PYTHON="$VIRTUAL_ENV/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  TARGET_PYTHON="$CONDA_PREFIX/bin/python"
elif command -v python >/dev/null 2>&1; then
  TARGET_PYTHON="$(command -v python)"
else
  TARGET_PYTHON="$(command -v python3)"
fi

echo "目标解释器：$TARGET_PYTHON"
echo "PyTorch 后端：$BACKEND"

# uv 会探测机器上的 GPU，并把 torch/torchvision 解析到匹配的 PyTorch 索引。
# 镜像中已安装且满足版本要求的 ROCm torch 会被保留，不会平白重装。
uv pip install --python "$TARGET_PYTHON" --torch-backend "$BACKEND" -e "$ROOT"
uv pip install --python "$TARGET_PYTHON" \
  "pytest>=9.2.0" "pytest-cov>=7.1.0" "ruff>=0.17.8" "ty>=1.5.0"

"$TARGET_PYTHON" - <<'PY'
import torch

print(f"torch={torch.__version__}, hip={torch.version.hip}, cuda={torch.version.cuda}")
assert torch.version.hip is not None, "当前 torch 不是 ROCm 构建"
assert torch.cuda.is_available(), "ROCm torch 看不到 AMD GPU"
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
PY

echo "环境已就绪：$TARGET_PYTHON"
echo "启动训练：$TARGET_PYTHON -m rops.train --config $ROOT/configs/pretrain.yaml"
