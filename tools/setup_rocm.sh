#!/usr/bin/env bash
# 在已预装 ROCm PyTorch 的镜像里同步 ROPS；不会安装或替换 torch。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${ROPS_PYPI_INDEX:-}" ]]; then
  PYPI_INDEXES=("$ROPS_PYPI_INDEX")
else
  # 国内部分镜像会为索引页返回 200，却对 wheel 文件返回 403；官方源优先，镜像作为回退。
  PYPI_INDEXES=(
    "https://pypi.org/simple"
    "https://mirrors.aliyun.com/pypi/simple/"
    "https://pypi.tuna.tsinghua.edu.cn/simple"
  )
fi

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
printf '轻量依赖源回退顺序：%s\n' "${PYPI_INDEXES[*]}"

if ! "$TARGET_PYTHON" -c 'import torch; raise SystemExit(0 if torch.version.hip is not None else 1)' >/dev/null 2>&1; then
  echo "该解释器没有 ROCm PyTorch。" >&2
  echo "请用 ROPS_PYTHON=/镜像环境/bin/python 指定解释器；" >&2
  echo "若要从头安装依赖环境，请改用全新环境执行：uv sync --extra rocm72" >&2
  exit 1
fi

install_with_fallback() {
  local index
  for index in "${PYPI_INDEXES[@]}"; do
    echo "尝试依赖源：$index"
    if uv pip install --python "$TARGET_PYTHON" --default-index "$index" "$@"; then
      return 0
    fi
  done
  return 1
}

# torch 只存在于 accelerator extras，不在项目基础依赖中。
# 因此这里只会安装 ROPS、核心依赖和开发工具，不会下载或覆盖镜像的 torch。
install_with_fallback -e "$ROOT"
install_with_fallback \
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
