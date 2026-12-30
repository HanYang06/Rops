# 在 AMD Instinct 上训练

ROPS 的设备代码沿用 PyTorch 的 `torch.cuda` 接口；ROCm/HIP 构建会自动把这些调用映射到 AMD GPU，因此 YAML 里的 `training.device: auto` 不需要改成 `hip`。

## 为什么不能直接 `uv sync`

`uv.lock` 当前把 Linux 的 torch 固定到项目声明的 CUDA 13.0 索引。CUDA 和 ROCm 机器在依赖解析看来都是 Linux x86_64，`uv sync` 不会根据显卡品牌替换已经锁定的来源。

uv 的 `uv pip` 接口已经提供自动选择：

```bash
uv pip install --torch-backend auto -e .
```

uv 会查询机器上的 CUDA、AMD GPU 与 Intel GPU 信息，再为 `torch`、`torchvision` 等 PyTorch 生态包选择对应索引。如果训练镜像已经装有满足版本要求且可用的 ROCm torch，它不会被重新下载。

## 同步训练镜像

先进入镜像中带 PyTorch 的 Python 环境，然后在项目根目录执行：

```bash
bash tools/setup_rocm.sh
```

脚本本身不判断显卡，也不下载固定 wheel；它只是选中当前镜像解释器，把依赖安装交给 uv：

1. `uv pip install --torch-backend auto -e .` 同步项目运行依赖。
2. 补装 pytest、Ruff 和 ty。
3. 最后打印 `torch.version.hip`、GPU 名称和显存，确认 ROCm 可用。

如果当前环境没有激活，可显式指定镜像解释器：

```bash
ROPS_PYTHON=/opt/venv/bin/python bash tools/setup_rocm.sh
```

## 手动命令

如果不想用脚本，直接运行：

```bash
uv pip install --python "$(command -v python)" --torch-backend auto -e .
uv pip install --python "$(command -v python)" "pytest>=9.2.0" "pytest-cov>=7.1.0" "ruff>=0.17.8" "ty>=1.5.0"
```

若自动探测因镜像工具缺失而没有识别 AMD GPU，可以显式指定 ROCm 后端，由 uv 选择匹配的官方 wheel：

```bash
ROPS_TORCH_BACKEND=rocm7.2 bash tools/setup_rocm.sh
```

也可以直接运行 `uv pip install --torch-backend rocm7.2 -e .`。截至当前 uv 版本，`--torch-backend` 属于 `uv pip` 接口，尚不能用于 `uv sync`。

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
