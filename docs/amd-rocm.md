# 加速器环境与 AMD ROCm

PyTorch 为 CPU、CUDA 与 ROCm 发布不同的 wheel 索引。CUDA 和 ROCm 机器在普通 Python 环境标记中都可能是 `Linux x86_64`，因此单纯依赖 `sys_platform` 无法判断应该安装哪一种。ROPS 按 uv 官方推荐方式，把加速器建模为互斥 extras，让同一份锁文件保存多个解析分支。

## 三种安装路径

| 场景 | 命令 | 结果 |
| --- | --- | --- |
| NVIDIA 机器 | `uv sync --extra cu130 --extra tracking` | 创建 `.venv`，安装 torch、torchvision 与 TensorBoard |
| 干净环境安装 ROCm | `uv sync --extra rocm72 --extra tracking` | 安装 ROCm torch、torchvision、triton-rocm 与 TensorBoard |
| 镜像已经带 ROCm PyTorch | `uv sync --active --inexact`，或 `bash tools/setup_rocm.sh` | 只安装 ROPS 核心依赖和开发工具，不安装、升级或删除现有 torch |

`cpu`、`cu130`、`rocm72` 在 `[tool.uv] conflicts` 中声明为互斥，避免一次装进两套不兼容的加速器运行库。基础依赖只保留训练必需的数据处理与分词包；torch 属于 accelerator extras，TensorBoard 属于 `tracking`，魔搭客户端属于 `hub`。

## 预装 PyTorch 的 DSW 镜像

先用镜像提供的解释器检查：

```bash
python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.hip, torch.version.cuda, torch.cuda.is_available())"
```

正确的 ROCm 环境应满足 `torch.version.hip` 非空、`torch.version.cuda` 为空、GPU 可见。若默认 `/usr/bin/python` 没有 torch，可检查常见镜像环境：

```bash
which -a python python3
ls -l /opt/conda/bin/python /opt/venv/bin/python /usr/local/bin/python 2>/dev/null
```

找到解释器后执行：

```bash
ROPS_PYTHON=/opt/conda/bin/python bash tools/setup_rocm.sh
```

脚本只安装 ROPS 核心依赖和开发工具。因为 torch、torchvision、triton-rocm 都只存在于 accelerator extras，TensorBoard 与魔搭客户端也属于独立 extras，这条命令不会触碰镜像自带 torch，也不会因 TensorBoard wheel 被镜像拒绝而中断。若目标解释器没有 ROCm torch，脚本会停止，不联网下载大型 wheel。

镜像的 PyTorch 可能是例如 `2.12.0+git...+rocm7.2` 这样的构建，版本号无需等于锁文件里的 `2.14.1+rocm7.2`；脚本只检查它是否为 ROCm 构建。轻量依赖默认先访问官方 PyPI，失败后依次回退阿里云和清华索引。部分国内镜像会为索引页返回 200，却对具体 wheel 文件返回 403，因此自动回退发生在真实安装阶段。也可以只指定一个源：`ROPS_PYPI_INDEX=https://pypi.org/simple bash tools/setup_rocm.sh`。

已经激活镜像虚拟环境时，也可以直接让 uv 项目接口同步：

```bash
uv sync --active --inexact
```

这里不能省略 `--inexact`，否则 uv 会把环境中不属于当前锁选择的预装包当作多余项移除。

## 干净 ROCm 环境

如果镜像本身没有 PyTorch，在全新的虚拟环境中执行：

```bash
uv sync --extra rocm72
```

uv 会按锁文件从官方 `rocm7.2` 索引安装 `torch==2.14.1+rocm7.2`、torchvision 与 Triton。这是可选加速器的显式选择，不依赖 `auto` 猜测显卡。

## 为什么之前 `uv sync` 会装 CUDA 包

旧配置把 torch 放在基础依赖中，并给所有 Linux 环境固定到 `cu130`。`uv sync` 因而解析出 `nvidia-cudnn-cu13`、cuBLAS 等 NVIDIA 运行库。现在 base dependencies 不含 torch；不指定 accelerator extra 时，`uv sync` 不会再选中任何 CUDA 包。

uv 的 `uv pip --torch-backend auto` 仍可用于临时环境，但本仓库的正式、可复现入口是显式 extras。

## 验证与训练

```bash
python -c "import torch; print(torch.__version__, torch.version.hip, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m rops.train --config configs/pretrain.yaml
```

DSW 镜像首次同步若没有安装 `tracking` extra，train 会打印一条提示并继续训练；核心训练不依赖 TensorBoard。安装好 TensorBoard 后，默认监听 `127.0.0.1:6006`；从本机做 SSH 端口转发：

```bash
ssh -L 6006:127.0.0.1:6006 user@training-host
```

默认配置约 6830 万参数，是按 12–20 GB 显存写的。可以先跑 20 步确认 ROCm 兼容性，再增大 `training.batch_size` 并减小梯度累积，利用 192 GB 显存。ROCm 上会自动关闭 fused AdamW，模型结构不变。
