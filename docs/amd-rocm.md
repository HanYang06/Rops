# Linux、Windows 与 AMD ROCm 环境

PyTorch 的 CUDA 与 ROCm wheel 来自不同索引，而这两种机器在 Python 环境标记里都可以是 `Linux x86_64`。项目只在能够确定时写入锁文件，其余情况交给运行环境。

## Windows：自动使用 CUDA 13.0

Windows 平台明确使用 NVIDIA CUDA 13.0。项目通过 `sys_platform == 'win32'` 标记把 torch 与 torchvision 指向 PyTorch CUDA 13.0 索引：

```powershell
uv sync
uv run rops-train --config configs/pretrain.yaml
```

不需要额外 accelerator extra，`uv.lock` 的 Windows 分支自动包含 `torch==2.14.1+cu130` 与对应 torchvision。

## Linux：锁文件不猜 GPU

Linux 基础依赖不包含 torch。这样 `uv sync` 不会在一台 AMD 机器上按平台标记误装 NVIDIA CUDA 库，也不会强迫用户先下载另一套 PyTorch。

### 已预装 ROCm PyTorch 的训练镜像

DSW 等镜像可能自带 `torch 2.12.0+git...+rocm7.2` 一类构建；它不必等于锁文件版本。先用镜像解释器确认：

```bash
/usr/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.version.cuda, torch.cuda.is_available())"
```

`torch.version.hip` 非空、`torch.version.cuda` 为空、GPU 可见即可。随后复用：

```bash
ROPS_PYTHON=/usr/bin/python bash tools/setup_rocm.sh
/usr/bin/python -m rops.train --config configs/pretrain.yaml
```

脚本只安装 ROPS 核心依赖和基础开发工具，不安装或替换 torch。TensorBoard 与 ModelScope 客户端属于完整 `dev` 依赖组，不在镜像轻量同步中强行安装。TensorBoard 缺失时训练继续并跳过网页指标。

已经激活镜像虚拟环境时，也可以：

```bash
uv sync --active --inexact --no-dev
```

`--inexact` 防止 uv 删除环境中不属于当前项目的基础包，例如镜像预装的 torch；`--no-dev` 避免安装 TensorBoard 和魔搭客户端等开发工具。

### 从零安装 Linux PyTorch

uv 的临时安装接口支持按硬件探测选择后端：

```bash
uv pip install --torch-backend auto -e .
```

在某些容器里 `auto` 无法正确看到 AMD 驱动，可能误选 CUDA；此时显式指定：

```bash
uv pip install --torch-backend rocm7.2 "torch==2.14.1" "torchvision==0.29.1"
```

注意这条命令会从 PyTorch 官方索引下载大型 ROCm wheel。如果 DSW 到官方 R2 存储连接超时，应使用镜像预装 torch，而不是反复重试下载。

截至当前 uv 版本，`--torch-backend` 只属于 `uv pip` 接口，不能用于 `uv sync`；因此 Linux 加速器选择不写进项目锁文件。

## TensorBoard 与 ModelScope 解耦

本地完整开发环境直接执行 `uv sync`，默认会安装 `dev` 组：TensorBoard 用于网页监控，ModelScope Hub 用于数据集传输，同时包含 pytest、Ruff 与 ty。tensorboard 与 ModelScope 都不会进入模型运行时依赖。

## 验证

```bash
/usr/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

训练机远程运行时，TensorBoard 使用训练机 `127.0.0.1:6006`；从本机转发：

```bash
ssh -L 6006:127.0.0.1:6006 user@training-host
```
