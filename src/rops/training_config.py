"""训练实验的 YAML 配置模型。"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from .config import RopsConfig


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    """成熟 tokenizer 的本地位置和可复现下载来源。"""

    file: Path = Path("artifacts/tokenizer/qwen3-0.6b-base/tokenizer.json")
    source: Literal["modelscope", "huggingface"] = "modelscope"
    repo_id: str = "Qwen/Qwen3-0.6B-Base"
    revision: str = "master"
    sha256: str = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    eos_token: str = "<|endoftext|>"

    def __post_init__(self) -> None:
        if not str(self.file):
            raise ValueError("tokenizer.file 不能为空。")
        if self.source not in ("modelscope", "huggingface"):
            raise ValueError("tokenizer.source 只能是 modelscope 或 huggingface。")
        if not self.repo_id or "/" not in self.repo_id:
            raise ValueError("tokenizer.repo_id 必须符合 owner/name。")
        if not self.revision:
            raise ValueError("tokenizer.revision 不能为空。")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("tokenizer.sha256 必须是 64 位小写十六进制。")
        if not self.eos_token:
            raise ValueError("tokenizer.eos_token 不能为空。")


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Parquet 输入、质量过滤和二进制 token 缓存。"""

    parquet_glob: str = "data/raw/ultrafineweb-zh/data/ultrafineweb_zh/*.parquet"
    cache_dir: Path = Path("artifacts/data/ultrafineweb-zh-qwen3-0.6b")
    train_tokens: int = 20_000_000
    validation_tokens: int = 100_000
    validation_fraction: float = 0.01
    min_score: float | None = None
    min_chars: int = 200
    max_chars: int = 200_000
    log_interval_docs: int = 1000
    rebuild_cache: bool = False

    def __post_init__(self) -> None:
        if not self.parquet_glob:
            raise ValueError("data.parquet_glob 不能为空。")
        if self.train_tokens <= 0:
            raise ValueError("data.train_tokens 必须大于 0。")
        if self.validation_tokens < 0:
            raise ValueError("data.validation_tokens 不能为负数。")
        if self.validation_tokens > 0 and not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("需要验证集时，data.validation_fraction 必须在 (0, 1) 之间。")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("data.validation_fraction 必须在 [0, 1) 之间。")
        if self.min_chars < 0 or self.max_chars <= self.min_chars:
            raise ValueError("需要满足 0 <= min_chars < max_chars。")
        if self.log_interval_docs <= 0:
            raise ValueError("data.log_interval_docs 必须大于 0。")


@dataclass(frozen=True, slots=True)
class TensorBoardConfig:
    """TensorBoard 网页服务配置。"""

    enabled: bool = True
    directory: Path = Path("artifacts/runs/rops-ultrafineweb-zh")
    launch_server: bool = True
    host: str = "127.0.0.1"
    port: int = 6006
    flush_seconds: int = 10

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("training.tensorboard.host 不能为空。")
        if not 1 <= self.port <= 65535:
            raise ValueError("training.tensorboard.port 必须在 1 到 65535 之间。")
        if self.flush_seconds <= 0:
            raise ValueError("training.tensorboard.flush_seconds 必须大于 0。")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """优化器、混合精度、验证和检查点策略。"""

    seed: int = 42
    device: str = "auto"
    minimum_vram_gb: float = 12.0
    checkpoint_dir: Path = Path("artifacts/checkpoints/rops-ultrafineweb-zh")
    resume_from: Path | None = None
    max_steps: int = 5000
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 6e-4
    minimum_learning_rate_ratio: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    mixed_precision: str = "bf16"
    log_interval: int = 10
    eval_interval: int = 200
    eval_batches: int = 16
    save_interval: int = 200
    tensorboard: TensorBoardConfig = TensorBoardConfig()

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("training.seed 不能为负数。")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("training.device 只能是 auto、cpu、cuda 或 mps。")
        if self.minimum_vram_gb < 0.0:
            raise ValueError("training.minimum_vram_gb 不能为负数。")
        if self.max_steps <= 0:
            raise ValueError("training.max_steps 必须大于 0。")
        if self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("batch_size 和 gradient_accumulation_steps 必须大于 0。")
        if self.learning_rate <= 0.0:
            raise ValueError("training.learning_rate 必须大于 0。")
        if not 0.0 <= self.minimum_learning_rate_ratio <= 1.0:
            raise ValueError("training.minimum_learning_rate_ratio 必须在 [0, 1]。")
        if self.warmup_steps < 0:
            raise ValueError("training.warmup_steps 不能为负数。")
        if self.weight_decay < 0.0 or self.grad_clip < 0.0:
            raise ValueError("weight_decay 和 grad_clip 不能为负数。")
        if self.mixed_precision not in ("none", "bf16", "fp16"):
            raise ValueError("mixed_precision 只能是 none、bf16 或 fp16。")
        for name in ("log_interval", "eval_interval", "eval_batches", "save_interval"):
            if getattr(self, name) <= 0:
                raise ValueError(f"training.{name} 必须大于 0。")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """一份完整训练实验。"""

    model: RopsConfig
    tokenizer: TokenizerConfig
    data: DataConfig
    training: TrainingConfig


def _dataclass_values(cls: type[Any], raw: Any, path: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError(f"配置节点 {path} 必须是映射。")
    allowed = {field.name for field in fields(cls)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"配置节点 {path} 含未知字段：{sorted(unknown)}")
    return cast(dict[str, Any], raw)


def _build_model(raw: Any) -> RopsConfig:
    values = _dataclass_values(RopsConfig, raw, "model")
    if "vocab_size" not in values:
        raise ValueError("model.vocab_size 是必填项。")
    return RopsConfig(**values)


def _build_tokenizer(raw: Any, root: Path) -> TokenizerConfig:
    values = _dataclass_values(TokenizerConfig, raw, "tokenizer")
    if isinstance(values.get("file"), str):
        values["file"] = root / values["file"]
    return TokenizerConfig(**values)


def _build_data(raw: Any, root: Path) -> DataConfig:
    values = _dataclass_values(DataConfig, raw, "data")
    if isinstance(values.get("cache_dir"), str):
        values["cache_dir"] = root / values["cache_dir"]
    return DataConfig(**values)


def _build_tensorboard(raw: Any, root: Path) -> TensorBoardConfig:
    values = _dataclass_values(TensorBoardConfig, raw, "training.tensorboard")
    if isinstance(values.get("directory"), str):
        values["directory"] = root / values["directory"]
    return TensorBoardConfig(**values)


def _build_training(raw: Any, root: Path) -> TrainingConfig:
    values = _dataclass_values(TrainingConfig, raw, "training")
    if "tensorboard" in values:
        values["tensorboard"] = _build_tensorboard(values["tensorboard"], root)
    for name in ("checkpoint_dir", "resume_from"):
        if isinstance(values.get(name), str):
            values[name] = root / values[name]
    return TrainingConfig(**values)


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> None:
    """把 ``training.max_steps=20`` 这样的命令行覆盖写入原始 YAML。"""
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"覆盖项必须是 key=value，收到 {override!r}。")
        dotted, raw_value = override.split("=", 1)
        parts = dotted.split(".")
        if not all(parts):
            raise ValueError(f"覆盖项路径无效：{dotted!r}。")
        node: dict[str, Any] = raw
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise TypeError(f"覆盖路径 {dotted!r} 经过非映射节点。")
            node = cast(dict[str, Any], child)
        node[parts[-1]] = yaml.safe_load(raw_value)


def load_experiment_config(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """读取 YAML，解析相对项目根目录的路径，并拒绝拼错的字段。"""
    config_path = Path(path).resolve()
    root = Path(project_root).resolve() if project_root is not None else config_path.parent.parent
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("YAML 顶层必须是映射。")
    raw = cast(dict[str, Any], loaded)
    if overrides:
        apply_overrides(raw, overrides)
    unknown = set(raw) - {"model", "tokenizer", "data", "training"}
    if unknown:
        raise ValueError(f"YAML 顶层含未知字段：{sorted(unknown)}")
    return ExperimentConfig(
        model=_build_model(raw.get("model")),
        tokenizer=_build_tokenizer(raw.get("tokenizer"), root),
        data=_build_data(raw.get("data"), root),
        training=_build_training(raw.get("training"), root),
    )
