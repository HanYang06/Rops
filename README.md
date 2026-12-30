# ROPS

**R**esearch **O**n **P**yTorch **S**tack

ROPS 是一个从基础预训练开始验证“现代共享主干 + 内部隐状态反馈”的小语言模型实验。模型除了普通的外部 token 输入与词表输出，还有一组内部状态输入/输出头：隐状态可以不经过分词和采样，直接返回共享主干，形成连续的内部推理循环。

当前实现采用 RoPE、RMSNorm、SwiGLU、分组查询注意力和 PyTorch 融合缩放点积注意力，并提供固定反馈步数及可微软退出两种模式。基础预训练默认先使用固定反馈步数，避免路由在架构收益尚未确认时引入额外变量。

## 环境

项目要求 Python 3.14，包和训练工具由 `uv` 管理：

```powershell
uv sync --extra cu130 --extra tracking
```

PyTorch 不在基础依赖中，而是通过互斥的加速器 extras 安装：NVIDIA 使用 `cu130`，干净的 AMD ROCm 环境使用 `rocm72`，纯 CPU 使用 `cpu`。默认训练配置面向至少 12 GB 显存的 GPU；预装 ROCm PyTorch 的镜像如何复用现有 torch，见 [`docs/amd-rocm.md`](docs/amd-rocm.md)。

## 训练

完整配置在 [`configs/pretrain.yaml`](configs/pretrain.yaml)，运行方法见 [`docs/pretraining.md`](docs/pretraining.md)。最短路径：

```powershell
# 下载数据分片
uv run --extra cu130 python tools/download.py

# 只准备二进制 token 缓存
uv run --extra cu130 rops-train --config configs/pretrain.yaml --prepare-only

# 启动训练；TensorBoard 默认自动运行在 http://127.0.0.1:6006/
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml
```

训练入口会流式读取 Ultra-FineWeb Parquet，使用 `Qwen/Qwen3-0.6B-Base` tokenizer，缓存训练与验证 token 流，并提供混合精度、梯度累积、余弦学习率、梯度裁剪、验证、检查点保存与断点恢复。

通过魔搭上传或下载大型数据集见 [`docs/modelscope.md`](docs/modelscope.md)。

## 模型接口

- [`configs/pretrain.yaml`](configs/pretrain.yaml)：模型与训练实验配置。
- [`src/rops/rops.py`](src/rops/rops.py)：现代共享主干、四个 I/O 端口和内部反馈循环。
- [`src/rops/router.py`](src/rops/router.py)：两层退出路由器。
- [`src/rops/data.py`](src/rops/data.py)：Parquet 清洗、分词和二进制缓存。
- [`src/rops/train.py`](src/rops/train.py)：训练入口与 TensorBoard 集成。

## 检查

```powershell
uv run --extra cu130 --extra tracking --extra hub ruff check .
uv run --extra cu130 --extra tracking --extra hub ruff format --check .
uv run --extra cu130 --extra tracking --extra hub ty check
uv run --extra cu130 --extra tracking --extra hub pytest
```
