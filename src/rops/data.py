"""Ultra-FineWeb Parquet 流式读取和二进制 token 缓存。"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .training_config import DataConfig, TokenizerConfig

CACHE_VERSION = 1


class EncodingLike(Protocol):
    ids: list[int]


class TokenizerLike(Protocol):
    def encode(self, input: str, *, add_special_tokens: bool = True) -> EncodingLike: ...

    def get_vocab_size(self) -> int: ...

    def token_to_id(self, token: str) -> int | None: ...


@dataclass(frozen=True, slots=True)
class TokenizedCorpus:
    """可随机读取的训练与验证 token 流。"""

    train: np.ndarray
    validation: np.ndarray
    tokenizer: TokenizerLike
    eos_id: int
    dtype: np.dtype[Any]

    def close(self) -> None:
        """释放 Windows 下仍被 memmap 占用的文件句柄。"""
        for stream in (self.train, self.validation):
            mapping = getattr(stream, "_mmap", None)
            if mapping is not None:
                mapping.close()


def load_tokenizer(
    config: TokenizerConfig,
    *,
    log: Callable[[str], None] = print,
) -> TokenizerLike:
    """加载本地 tokenizer；缺失时从配置的数据源下载并校验内容哈希。"""
    if config.file.is_file():
        _verify_tokenizer_hash(config.file, config.sha256)
    else:
        config.file.parent.mkdir(parents=True, exist_ok=True)
        if config.source == "modelscope":
            _download_modelscope_tokenizer(config, log=log)
        else:
            log(f"本地没有 tokenizer，正在从 Hugging Face 下载 {config.repo_id}@{config.revision}")
            downloaded = Tokenizer.from_pretrained(config.repo_id, revision=config.revision)
            downloaded.save(str(config.file))
            _verify_tokenizer_hash(config.file, config.sha256)
    tokenizer = Tokenizer.from_file(str(config.file))
    # tokenizers 1.x 先编辑再 compile；0.x 的 Tokenizer 本身已经可直接编码。
    compiled = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    return cast(TokenizerLike, compiled)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_tokenizer_hash(path: Path, expected: str) -> None:
    actual = _file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"tokenizer 文件哈希不匹配：期望 {expected}，实际 {actual}。"
            "如果明确要升级词表，请同步更新 tokenizer.sha256 并重建数据缓存。"
        )


def _download_modelscope_tokenizer(
    config: TokenizerConfig,
    *,
    log: Callable[[str], None],
) -> None:
    repo_id = quote(config.repo_id, safe="/")
    revision = quote(config.revision, safe="")
    url = f"https://www.modelscope.cn/models/{repo_id}/resolve/{revision}/tokenizer.json"
    temporary = config.file.with_suffix(config.file.suffix + ".tmp")
    digest = hashlib.sha256()
    log(f"本地没有 tokenizer，正在从 ModelScope 下载 {config.repo_id}@{config.revision}")
    try:
        request = Request(url, headers={"User-Agent": "ROPS-tokenizer-downloader/0.1"})
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != config.sha256:
            raise ValueError(
                f"ModelScope tokenizer 哈希不匹配：期望 {config.sha256}，实际 {actual}。"
            )
        os.replace(temporary, config.file)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    log(f"tokenizer 已保存到 {config.file}（SHA-256 {actual}）")


def _metadata(
    config: DataConfig,
    tokenizer_hash: str,
    eos_id: int,
    dtype: np.dtype[Any],
) -> dict[str, Any]:
    return {
        "version": CACHE_VERSION,
        "tokenizer_sha256": tokenizer_hash,
        "eos_id": eos_id,
        "dtype": dtype.name,
        "parquet_glob": config.parquet_glob,
        "train_tokens": config.train_tokens,
        "validation_tokens": config.validation_tokens,
        "validation_fraction": config.validation_fraction,
        "min_score": config.min_score,
        "min_chars": config.min_chars,
        "max_chars": config.max_chars,
    }


def _load_cached(
    config: DataConfig,
    metadata: dict[str, Any],
    tokenizer: TokenizerLike,
    eos_id: int,
    dtype: np.dtype[Any],
) -> TokenizedCorpus | None:
    metadata_path = config.cache_dir / "metadata.json"
    train_path = config.cache_dir / "train.bin"
    validation_path = config.cache_dir / "validation.bin"
    if config.rebuild_cache or not all(
        path.is_file() for path in (metadata_path, train_path, validation_path)
    ):
        return None
    try:
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if saved != metadata:
        return None
    expected_train = config.train_tokens * dtype.itemsize
    expected_validation = config.validation_tokens * dtype.itemsize
    if (
        train_path.stat().st_size != expected_train
        or validation_path.stat().st_size != expected_validation
    ):
        return None
    train = _open_stream(train_path, config.train_tokens, dtype)
    validation = _open_stream(validation_path, config.validation_tokens, dtype)
    return TokenizedCorpus(train, validation, tokenizer, eos_id, dtype)


def _open_stream(path: Path, count: int, dtype: np.dtype[Any]) -> np.ndarray:
    """零长度流用普通空数组；部分平台不允许 mmap 零字节文件。"""
    if count == 0:
        return np.empty((0,), dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=(count,))


def _is_validation(content: str, fraction: float) -> bool:
    if fraction <= 0.0:
        return False
    digest = hashlib.blake2b(content.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little") % 10_000
    return value < round(fraction * 10_000)


def prepare_token_cache(
    config: DataConfig,
    tokenizer: TokenizerLike,
    *,
    root: Path,
    tokenizer_file: Path,
    eos_token: str,
    log: Callable[[str], None] = print,
) -> TokenizedCorpus:
    """流式分词到 ``train.bin`` 与 ``validation.bin``，可安全重复执行。"""
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"tokenizer 中没有 EOS token {eos_token!r}。")
    vocab_size = tokenizer.get_vocab_size()
    dtype = np.dtype(np.uint16 if vocab_size <= 65_535 else np.uint32)
    tokenizer_hash = _file_sha256(tokenizer_file)
    metadata = _metadata(config, tokenizer_hash, eos_id, dtype)
    cached = _load_cached(config, metadata, tokenizer, eos_id, dtype)
    if cached is not None:
        log(f"复用 token 缓存：{config.cache_dir}")
        return cached

    paths = [Path(path) for path in sorted(glob.glob(str(root / config.parquet_glob)))]
    if not paths:
        raise FileNotFoundError(f"没有匹配到 Parquet：{root / config.parquet_glob}")
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    train_tmp = config.cache_dir / "train.bin.tmp"
    validation_tmp = config.cache_dir / "validation.bin.tmp"
    metadata_tmp = config.cache_dir / "metadata.json.tmp"
    train_path = config.cache_dir / "train.bin"
    validation_path = config.cache_dir / "validation.bin"
    metadata_path = config.cache_dir / "metadata.json"

    train_count = 0
    validation_count = 0
    train_buffer: list[int] = []
    validation_buffer: list[int] = []
    documents_seen = 0
    documents_kept = 0

    log(
        f"开始流式分词：{len(paths)} 个 Parquet，目标 "
        f"train={config.train_tokens:,} / validation={config.validation_tokens:,}"
    )
    with train_tmp.open("wb") as train_file, validation_tmp.open("wb") as val_file:

        def flush(split: str) -> None:
            nonlocal train_buffer, validation_buffer
            if split == "train" and train_buffer:
                np.asarray(train_buffer, dtype=dtype).tofile(train_file)
                train_buffer = []
            elif split == "validation" and validation_buffer:
                np.asarray(validation_buffer, dtype=dtype).tofile(val_file)
                validation_buffer = []

        def append(split: str, ids: list[int]) -> None:
            nonlocal train_count, validation_count
            if split == "train":
                remaining = config.train_tokens - train_count
                accepted = ids[:remaining]
                train_buffer.extend(accepted)
                train_count += len(accepted)
                if len(train_buffer) >= 65_536:
                    flush("train")
            else:
                remaining = config.validation_tokens - validation_count
                accepted = ids[:remaining]
                validation_buffer.extend(accepted)
                validation_count += len(accepted)
                if len(validation_buffer) >= 65_536:
                    flush("validation")

        finished = False
        for path in paths:
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=256, columns=["content", "score"]):
                contents = batch.column(0).to_pylist()
                scores = batch.column(1).to_pylist()
                for content, score_text in zip(contents, scores, strict=True):
                    documents_seen += 1
                    if documents_seen % config.log_interval_docs == 0:
                        log(
                            f"  已扫描 {documents_seen:,} 篇，保留 {documents_kept:,} 篇；"
                            f"train {train_count:,}/{config.train_tokens:,}，"
                            f"validation {validation_count:,}/{config.validation_tokens:,}"
                        )
                    if not isinstance(content, str):
                        continue
                    length = len(content)
                    if length < config.min_chars or length > config.max_chars:
                        continue
                    if config.min_score is not None:
                        try:
                            score = float(score_text)
                        except (TypeError, ValueError):
                            continue
                        if score < config.min_score:
                            continue
                    is_validation = _is_validation(content, config.validation_fraction)
                    if is_validation and validation_count >= config.validation_tokens:
                        continue
                    if not is_validation and train_count >= config.train_tokens:
                        continue
                    ids = tokenizer.encode(content, add_special_tokens=False).ids
                    ids.append(eos_id)
                    append("validation" if is_validation else "train", ids)
                    documents_kept += 1
                    if (
                        train_count >= config.train_tokens
                        and validation_count >= config.validation_tokens
                    ):
                        finished = True
                        break
                if finished:
                    break
            flush("train")
            flush("validation")
            log(f"完成 {path.name}：已保留 {documents_kept:,} 篇")
            if finished:
                break
        flush("train")
        flush("validation")

    if train_count < config.train_tokens or validation_count < config.validation_tokens:
        train_tmp.unlink(missing_ok=True)
        validation_tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "Parquet 中可用文档不足："
            f"train {train_count:,}/{config.train_tokens:,}，"
            f"validation {validation_count:,}/{config.validation_tokens:,}，"
            f"扫描 {documents_seen:,} 篇。"
        )
    os.replace(train_tmp, train_path)
    os.replace(validation_tmp, validation_path)
    metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(metadata_tmp, metadata_path)
    log(
        f"token 缓存完成：扫描 {documents_seen:,} 篇，保留 {documents_kept:,} 篇，"
        f"train={train_count:,}，validation={validation_count:,}"
    )
    train = _open_stream(train_path, config.train_tokens, dtype)
    validation = _open_stream(validation_path, config.validation_tokens, dtype)
    return TokenizedCorpus(train, validation, tokenizer, eos_id, dtype)


def sample_batch(
    stream: np.ndarray,
    *,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """从一个二进制 token 流裁出输入和向后错一位的标签。"""
    if stream.ndim != 1 or stream.size <= block_size:
        raise ValueError(f"token 流长度必须大于 block_size={block_size}，收到 {stream.size}。")
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0。")
    starts = rng.integers(0, stream.size - block_size, size=batch_size)
    windows = np.stack(
        [stream[int(start) : int(start) + block_size + 1] for start in starts]
    ).astype(np.int64, copy=False)
    return windows[:, :-1], windows[:, 1:]
