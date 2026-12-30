# ROPS 基础预训练

默认实验配置在 [`configs/pretrain.yaml`](../configs/pretrain.yaml)。它使用 Qwen3 0.6B Base 的成熟 tokenizer、Ultra-FineWeb 中文分片和 ROPS 的现代主干，默认规模约 6830 万参数，面向至少 12 GB 显存的训练机。

加速器由互斥 extras 管理：NVIDIA 命令使用 `--extra cu130`，干净的 AMD ROCm 环境使用 `--extra rocm72`。预装 ROCm PyTorch 的镜像直接复用已有 torch，步骤见 [`amd-rocm.md`](amd-rocm.md)。

## 准备数据

先下载 Ultra-FineWeb 中文分片：

```powershell
uv run --extra cu130 python tools/download.py
```

只做 Parquet 流式读取、质量过滤、tokenizer 分词和二进制缓存，不启动模型：

```powershell
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml --prepare-only
```

默认缓存 2000 万训练 token 和 10 万验证 token，写到 `artifacts/data/ultrafineweb-zh-qwen3-0.6b`。重复执行会直接复用；修改 tokenizer、过滤规则或预算后会自动重建。

## 启动训练和网页监控

```powershell
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml
```

训练会在 `http://127.0.0.1:6006/` 自动启动 TensorBoard。网页包含训练/验证 loss、困惑度、学习率、吞吐、梯度范数、内部反馈步数、反馈头梯度和显存占用。

如果训练机没有桌面或浏览器，可在自己电脑上做 SSH 端口转发：

```powershell
ssh -L 6006:127.0.0.1:6006 user@training-host
```

登录后照常启动训练，再在本机打开 `http://127.0.0.1:6006/`。

也可以单独启动 TensorBoard：

```powershell
uv run --extra tracking tensorboard --logdir artifacts/runs --host 127.0.0.1 --port 6006
```

## 常用调整

命令行可以临时覆盖 YAML 字段，无需改文件：

```powershell
# 先跑 20 步检查吞吐与显存
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml --set training.max_steps=20

# 从最近检查点恢复
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml --set training.resume_from=artifacts/checkpoints/rops-ultrafineweb-zh/latest.pt

# 把预算扩大到 1 亿训练 token
uv run --extra cu130 --extra tracking rops-train --config configs/pretrain.yaml --prepare-only --set data.train_tokens=100000000
```

检查点保存在 `artifacts/checkpoints/rops-ultrafineweb-zh/`：`latest.pt` 每 200 步更新，`best.pt` 在验证损失改善时更新。按 `Ctrl+C` 也会尽量保存最新状态。
