# 在 AMD Instinct 上训练

ROPS 的设备代码沿用 PyTorch 的 `torch.cuda` 接口；ROCm/HIP 构建会自动把这些调用映射到 AMD GPU，因此 YAML 里的 `training.device: auto` 不需要改成 `hip`。

## 为什么不能直接 `uv sync`

`uv.lock` 当前把 Linux 的 torch 固定到项目声明的 CUDA 13.0 索引。CUDA 和 ROCm 机器在依赖解析看来都是 Linux x86_64，`uv sync` 不会根据显卡品牌替换已经锁定的来源。

uv 的 `uv pip` 接口提供 `--torch-backend auto`，它会查询 CUDA、AMD GPU 与 Intel GPU 信息后选择索引。但在部分 DSW 容器中，`/usr/bin/python` 并不是镜像预装 PyTorch 的解释器，`auto` 也可能解析成 `cu130`，从而尝试跨网络下载数 GB 的 CUDA wheel。出现这种情况时不要继续等待下载，应先定位带 ROCm PyTorch 的 Python。

## 同步训练镜像

先进入镜像中带 PyTorch 的 Python 环境，然后在项目根目录执行：

```bash
bash tools/setup_rocm.sh
```

脚本优先复用当前镜像里的 ROCm PyTorch。已经检测到 `torch.version.hip` 时，它使用 `--no-deps` 安装项目，只补轻量依赖，完全不触碰 torch：

1. 检测目标解释器能否导入 ROCm 版本的 torch。
2. 存在时执行 `uv pip install --no-deps -e .`，并补装其余运行和开发依赖。
3. 不存在时默认停止并提示定位镜像解释器，避免误下载数 GB wheel。
4. 最后打印 `torch.version.hip`、GPU 名称和显存，确认 ROCm 可用。

如果当前环境没有激活，可显式指定镜像解释器：

```bash
python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.hip)"
```

找到输出中带非空 `hip` 版本的解释器后：

```bash
ROPS_PYTHON=/opt/venv/bin/python bash tools/setup_rocm.sh
```

## 手动命令

确认目标解释器已经带 ROCm torch 后，也可以手动运行：

```bash
uv pip install --python /opt/venv/bin/python --no-deps -e .
uv pip install --python /opt/venv/bin/python "pytest>=9.2.0" "pytest-cov>=7.1.0" "ruff>=0.17.8" "ty>=1.5.0"
```

若目标解释器确实没有 ROCm torch，应显式指定后端，由 uv 选择官方 wheel：

```bash
ROPS_ALLOW_TORCH_INSTALL=1 ROPS_TORCH_BACKEND=rocm7.2 bash tools/setup_rocm.sh
```

也可以直接运行 `uv pip install --torch-backend rocm7.2 -e .`。截至当前 uv 版本，`--torch-backend` 属于 `uv pip` 接口，尚不能用于 `uv sync`。项目已放宽到 Python 3.12+，因此镜像的 Python 3.12.13 可以直接使用。

## 验证

系统侧：

```bash
amd-smi list
rocminfo | grep -E 'Name:|gfx'
```

Python 侧：

```bash
python -c "import torch; print(torch.__version__, torch.version.hip, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

ROCm 构建应当显示非空的 `torch.version.hip`、空的 `torch.version.cuda`，并且 `torch.cuda.is_available()` 为 `True`。

## 启动训练

```bash
python -m rops.train --config configs/pretrain.yaml
```

如果运行在远程训练机，TensorBoard 默认监听训练机的 `127.0.0.1:6006`；从本机做 SSH 端口转发即可：

```bash
ssh -L 6006:127.0.0.1:6006 user@training-host
```

## 192 GB 显存

默认 YAML 只有约 6830 万参数、每步有效 8192 tokens，是按 12–20 GB 显存写的保守配置。可以先保持默认配置跑 20 步确认 ROCm 兼容性，再增大 `training.batch_size`、同步减小 `training.gradient_accumulation_steps`，保持有效批大小不变并提高 GPU 利用率。

ROCm 上优化器会自动关闭 `fused=True` 路径；这优先保证跨后端兼容性，不影响模型结构或训练目标。
