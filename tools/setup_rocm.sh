#!/usr/bin/env bash
# 复用训练镜像中的 Python，并避免重复下载镜像已提供的 ROCm PyTorch。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${ROPS_TORCH_BACKEND:-rocm7.2}"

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

# 已有 ROCm torch 时跳过依赖解析并用 --no-deps 安装项目，绝不触发 torch 下载。
if "$TARGET_PYTHON" -c 'import torch; raise SystemExit(0 if torch.version.hip is not None else 1)' >/dev/null 2>&1; then
  echo "检测到现有 ROCm PyTorch，跳过 torch 下载"
  uv pip install --python "$TARGET_PYTHON" --no-deps -e "$ROOT"
else
  echo "目标解释器没有 ROCm PyTorch，已停止，避免误下载数 GB wheel。" >&2
  echo "请先定位镜像中带 ROCm torch 的 Python，再用 ROPS_PYTHON=/path/to/python 重试。" >&2
  if [[ "${ROPS_ALLOW_TORCH_INSTALL:-0}" != "1" ]]; then
    exit 1
  fi
  echo "ROPS_ALLOW_TORCH_INSTALL=1，将由 uv 安装 $BACKEND 构建"
  uv pip install --python "$TARGET_PYTHON" --torch-backend "$BACKEND" -e "$ROOT"
fi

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
