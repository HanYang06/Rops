"""ROPS 基础预训练入口：YAML 配置、二进制 token 流和 TensorBoard。"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .data import TokenizedCorpus, load_tokenizer, prepare_token_cache, sample_batch
from .rops import RopsModel
from .training_config import ExperimentConfig, load_experiment_config

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

CHECKPOINT_FORMAT = "rops-training-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_device(config: ExperimentConfig) -> torch.device:
    """解析设备，并在启动训练前做显存容量预检。"""
    setting = config.training.device
    if setting == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(setting)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("指定了 CUDA，但当前 PyTorch 看不到可用显卡。")
        properties = torch.cuda.get_device_properties(device)
        total_gb = properties.total_memory / 1024**3
        if total_gb < config.training.minimum_vram_gb:
            raise ValueError(
                f"当前 GPU 显存 {total_gb:.1f} GB，低于配置要求的 "
                f"training.minimum_vram_gb={config.training.minimum_vram_gb:.1f} GB；"
                "请换到训练机，或缩小 YAML 中的模型与批大小。"
            )
    elif device.type == "mps":
        if not (
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ):
            raise ValueError("指定了 MPS，但当前机器不可用。")
    elif device.type != "cpu":
        raise ValueError(f"不支持的设备：{device}")
    return device


def learning_rate_for_step(config: ExperimentConfig, step: int) -> float:
    """线性预热，然后余弦衰减到基础学习率的指定比例。"""
    training = config.training
    base = training.learning_rate
    minimum = base * training.minimum_learning_rate_ratio
    if step <= training.warmup_steps:
        return base * step / training.warmup_steps
    decay_steps = training.max_steps - training.warmup_steps
    progress = min(1.0, (step - training.warmup_steps) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum + (base - minimum) * cosine


@contextlib.contextmanager
def tensorboard_writer(
    config: ExperimentConfig,
) -> Generator[SummaryWriter | None]:
    """创建 SummaryWriter，并可按 YAML 自动启动 TensorBoard 网页进程。"""
    settings = config.training.tensorboard
    if not settings.enabled:
        yield None
        return
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print(
            "未安装 TensorBoard，训练会继续，但本次不记录网页指标。"
            "联网环境可安装 tracking extra 后重启训练。",
            flush=True,
        )
        yield None
        return
    settings.directory.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(settings.directory), flush_secs=settings.flush_seconds)
    process: subprocess.Popen[bytes] | None = None
    server_log = None
    try:
        if settings.launch_server:
            server_log_path = settings.directory / "tensorboard-server.log"
            server_log = server_log_path.open("wb")
            command = [
                sys.executable,
                "-m",
                "tensorboard.main",
                "--logdir",
                str(settings.directory.parent),
                "--host",
                settings.host,
                "--port",
                str(settings.port),
            ]
            process = subprocess.Popen(command, stdout=server_log, stderr=server_log)
            time.sleep(0.8)
            if process.poll() is None:
                print(
                    f"TensorBoard: http://{settings.host}:{settings.port}/ "
                    f"(日志 {settings.directory})",
                    flush=True,
                )
            else:
                print(
                    f"TensorBoard 未能启动，详见 {server_log_path}；训练会继续。",
                    flush=True,
                )
        yield writer
    finally:
        writer.close()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        if server_log is not None:
            server_log.close()


def _amp_settings(device: torch.device, mixed_precision: str) -> tuple[bool, torch.dtype | None]:
    if device.type != "cuda" or mixed_precision == "none":
        return False, None
    if mixed_precision == "bf16":
        return True, torch.bfloat16
    return True, torch.float16


def _create_optimizer(
    model: RopsModel, config: ExperimentConfig, device: torch.device
) -> torch.optim.AdamW:
    decay = [parameter for parameter in model.parameters() if parameter.dim() >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.training.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.training.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        # ROCm 对外沿用 torch.cuda API；关闭 fused 以获得更稳的跨后端兼容性。
        fused=device.type == "cuda" and getattr(torch.version, "hip", None) is None,
    )


def _save_checkpoint(
    path: Path,
    *,
    model: RopsModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_validation_loss": best_validation_loss,
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path,
    *,
    model: RopsModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, float]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"无法识别检查点格式，需要 {CHECKPOINT_FORMAT!r}。")
    if payload.get("model_config") != asdict(model.config):
        raise ValueError("检查点的模型配置与当前 YAML 不一致。")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    return int(payload["step"]), float(payload.get("best_validation_loss", math.inf))


@torch.no_grad()
def estimate_validation_loss(
    model: RopsModel,
    corpus: TokenizedCorpus,
    config: ExperimentConfig,
    device: torch.device,
) -> tuple[float | None, float | None]:
    """用固定随机种子评估验证流，所有轮次使用同一批窗口。"""
    if corpus.validation.size <= model.config.block_size:
        return None, None
    rng = np.random.default_rng(config.training.seed + 1234)
    enabled, dtype = _amp_settings(device, config.training.mixed_precision)
    was_training = model.training
    model.eval()
    losses: list[float] = []
    expected_steps: list[float] = []
    try:
        for _ in range(config.training.eval_batches):
            x_array, y_array = sample_batch(
                corpus.validation,
                block_size=model.config.block_size,
                batch_size=config.training.batch_size,
                rng=rng,
            )
            x = torch.from_numpy(x_array).to(device)
            y = torch.from_numpy(y_array).to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
                output = model(x, y)
            assert output.loss is not None
            assert output.expected_internal_steps is not None
            losses.append(output.loss.item())
            expected_steps.append(output.expected_internal_steps.mean().item())
    finally:
        model.train(was_training)
    return float(np.mean(losses)), float(np.mean(expected_steps))


def _tensorboard_metrics(
    writer: SummaryWriter | None,
    *,
    step: int,
    train_loss: float,
    learning_rate: float,
    tokens_per_second: float,
    grad_norm: float,
    expected_steps: float,
    feedback_grad_norm: float,
    device: torch.device,
) -> None:
    if writer is None:
        return
    writer.add_scalar("train/loss", train_loss, step)
    writer.add_scalar("train/perplexity", math.exp(min(train_loss, 20.0)), step)
    writer.add_scalar("train/learning_rate", learning_rate, step)
    writer.add_scalar("train/tokens_per_second", tokens_per_second, step)
    writer.add_scalar("train/grad_norm", grad_norm, step)
    writer.add_scalar("model/expected_internal_steps", expected_steps, step)
    writer.add_scalar("model/feedback_output_grad_norm", feedback_grad_norm, step)
    if device.type == "cuda":
        writer.add_scalar(
            "system/gpu_memory_allocated_gb",
            torch.cuda.memory_allocated(device) / 1024**3,
            step,
        )
        writer.add_scalar(
            "system/gpu_memory_reserved_gb",
            torch.cuda.memory_reserved(device) / 1024**3,
            step,
        )


def train_experiment(
    config: ExperimentConfig,
    *,
    root: Path = PROJECT_ROOT,
    prepare_only: bool = False,
) -> Path | None:
    """按配置准备数据并训练；返回最后保存的检查点。"""
    tokenizer = load_tokenizer(config.tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    if config.model.vocab_size != vocab_size:
        raise ValueError(
            f"model.vocab_size={config.model.vocab_size} 与 tokenizer 的 {vocab_size} 不一致。"
        )
    device = torch.device("cpu") if prepare_only else resolve_device(config)
    corpus = prepare_token_cache(
        config.data,
        tokenizer,
        root=root,
        tokenizer_file=config.tokenizer.file,
        eos_token=config.tokenizer.eos_token,
    )
    if prepare_only:
        return None

    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.training.seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = RopsModel(config.model).to(device)
    optimizer = _create_optimizer(model, config, device)
    use_fp16 = config.training.mixed_precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    start_step = 0
    best_validation = math.inf
    if config.training.resume_from is not None:
        start_step, best_validation = _load_checkpoint(
            config.training.resume_from,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
        )
        print(f"从 step {start_step:,} 恢复：{config.training.resume_from}", flush=True)

    device_detail = ""
    if device.type == "cuda":
        hip_version = getattr(torch.version, "hip", None)
        backend = f"ROCm {hip_version}" if hip_version else f"CUDA {torch.version.cuda}"
        device_detail = f" ({torch.cuda.get_device_name(device)}, {backend})"
    print(f"设备 {device}{device_detail}")
    print(
        f"模型 {model.num_parameters():,} 参数，{config.model.n_layer} 层，"
        f"宽度 {config.model.n_embd}，反馈步数 {config.model.feedback_steps}，"
        f"路由 {config.model.router_mode}",
        flush=True,
    )
    print(
        f"token train={corpus.train.size:,} validation={corpus.validation.size:,}；"
        f"每步 {config.training.batch_size * config.model.block_size * config.training.gradient_accumulation_steps:,} tokens",
        flush=True,
    )

    rng = np.random.default_rng(config.training.seed)
    amp_enabled, amp_dtype = _amp_settings(device, config.training.mixed_precision)
    last_checkpoint: Path | None = None

    with tensorboard_writer(config) as writer:
        if writer is not None:
            writer.add_text(
                "run/config",
                "\n".join(
                    [
                        f"device: {device}",
                        f"parameters: {model.num_parameters():,}",
                        f"feedback_steps: {config.model.feedback_steps}",
                        f"router_mode: {config.model.router_mode}",
                        f"train_tokens: {corpus.train.size:,}",
                    ]
                ),
                0,
            )
        initial_val, initial_steps = estimate_validation_loss(model, corpus, config, device)
        if initial_val is not None and start_step == 0:
            print(
                f"step 0 | val loss {initial_val:.4f} | internal steps {initial_steps:.3f}",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("val/loss", initial_val, 0)
                writer.add_scalar("val/perplexity", math.exp(min(initial_val, 20.0)), 0)

        interval_losses: list[float] = []
        interval_steps: list[float] = []
        interval_gradients: list[float] = []
        interval_feedback_gradients: list[float] = []
        interval_started = time.perf_counter()
        interval_tokens = 0

        try:
            for step in range(start_step + 1, config.training.max_steps + 1):
                model.train()
                learning_rate = learning_rate_for_step(config, step)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                micro_losses: list[float] = []
                micro_steps: list[float] = []

                for _ in range(config.training.gradient_accumulation_steps):
                    x_array, y_array = sample_batch(
                        corpus.train,
                        block_size=config.model.block_size,
                        batch_size=config.training.batch_size,
                        rng=rng,
                    )
                    x = torch.from_numpy(x_array).to(device)
                    y = torch.from_numpy(y_array).to(device)
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=amp_enabled,
                    ):
                        output = model(x, y)
                        assert output.loss is not None
                        raw_loss = output.loss.detach()
                        loss = output.loss / config.training.gradient_accumulation_steps
                    scaler.scale(loss).backward()
                    assert output.expected_internal_steps is not None
                    micro_losses.append(raw_loss.item())
                    micro_steps.append(output.expected_internal_steps.mean().item())

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                clip_value = (
                    config.training.grad_clip if config.training.grad_clip > 0.0 else math.inf
                )
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
                feedback_gradient = model.feedback_output.weight.grad
                feedback_grad_norm = (
                    feedback_gradient.detach().float().norm().item()
                    if feedback_gradient is not None
                    else 0.0
                )
                scaler.step(optimizer)
                scaler.update()

                step_loss = float(np.mean(micro_losses))
                expected_steps = float(np.mean(micro_steps))
                grad_norm_value = float(grad_norm.detach().float().item())
                interval_losses.append(step_loss)
                interval_steps.append(expected_steps)
                interval_gradients.append(grad_norm_value)
                interval_feedback_gradients.append(feedback_grad_norm)
                interval_tokens += (
                    config.training.batch_size
                    * config.model.block_size
                    * config.training.gradient_accumulation_steps
                )

                if step % config.training.log_interval == 0 or step == config.training.max_steps:
                    elapsed = max(time.perf_counter() - interval_started, 1e-9)
                    mean_loss = float(np.mean(interval_losses))
                    tokens_per_second = interval_tokens / elapsed
                    mean_steps = float(np.mean(interval_steps))
                    mean_grad = float(np.mean(interval_gradients))
                    mean_feedback_grad = float(np.mean(interval_feedback_gradients))
                    rate_text = ""
                    if device.type == "cuda":
                        rate_text = (
                            f" | VRAM {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB"
                        )
                    print(
                        f"step {step:,}/{config.training.max_steps:,} | "
                        f"train loss {mean_loss:.4f} | lr {learning_rate:.2e} | "
                        f"internal {mean_steps:.2f} | {tokens_per_second:,.0f} tok/s{rate_text}",
                        flush=True,
                    )
                    _tensorboard_metrics(
                        writer,
                        step=step,
                        train_loss=mean_loss,
                        learning_rate=learning_rate,
                        tokens_per_second=tokens_per_second,
                        grad_norm=mean_grad,
                        expected_steps=mean_steps,
                        feedback_grad_norm=mean_feedback_grad,
                        device=device,
                    )
                    interval_losses.clear()
                    interval_steps.clear()
                    interval_gradients.clear()
                    interval_feedback_gradients.clear()
                    interval_started = time.perf_counter()
                    interval_tokens = 0

                should_evaluate = (
                    step % config.training.eval_interval == 0 or step == config.training.max_steps
                )
                if should_evaluate:
                    val_loss, val_steps = estimate_validation_loss(model, corpus, config, device)
                    if val_loss is not None:
                        print(
                            f"step {step:,} | val loss {val_loss:.4f} | "
                            f"val ppl {math.exp(min(val_loss, 20.0)):.2f} | "
                            f"internal {val_steps:.2f}",
                            flush=True,
                        )
                        if writer is not None:
                            writer.add_scalar("val/loss", val_loss, step)
                            writer.add_scalar(
                                "val/perplexity",
                                math.exp(min(val_loss, 20.0)),
                                step,
                            )
                            if val_steps is not None:
                                writer.add_scalar("val/expected_internal_steps", val_steps, step)
                        if val_loss < best_validation:
                            best_validation = val_loss
                            best_path = config.training.checkpoint_dir / "best.pt"
                            _save_checkpoint(
                                best_path,
                                model=model,
                                optimizer=optimizer,
                                scaler=scaler,
                                step=step,
                                best_validation_loss=best_validation,
                            )

                should_save = (
                    step % config.training.save_interval == 0 or step == config.training.max_steps
                )
                if should_save:
                    latest = config.training.checkpoint_dir / "latest.pt"
                    _save_checkpoint(
                        latest,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        step=step,
                        best_validation_loss=best_validation,
                    )
                    last_checkpoint = latest
                    print(f"检查点已保存：{latest}", flush=True)
        except KeyboardInterrupt:
            interrupted_step = max(start_step, step if "step" in locals() else 0)
            latest = config.training.checkpoint_dir / "latest.pt"
            _save_checkpoint(
                latest,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                step=interrupted_step,
                best_validation_loss=best_validation,
            )
            last_checkpoint = latest
            print(
                f"\n收到中断，已保存 {latest}（step {interrupted_step:,}）。",
                flush=True,
            )

    return last_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 YAML 配置训练 ROPS 基础语言模型。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pretrain.yaml",
        help="YAML 实验配置",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="临时覆盖 YAML，例如 --set training.max_steps=20",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="只准备二进制 token 缓存，不启动模型训练",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_experiment_config(
            args.config,
            project_root=PROJECT_ROOT,
            overrides=list(args.overrides),
        )
        train_experiment(config, prepare_only=args.prepare_only)
    except (TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
