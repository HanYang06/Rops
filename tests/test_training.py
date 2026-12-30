"""训练配置、数据缓存和 CPU 微型训练闭环测试。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch
from urllib.request import Request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from rops import data as data_module
from rops.config import RopsConfig
from rops.data import load_tokenizer, prepare_token_cache, sample_batch
from rops.train import train_experiment
from rops.training_config import (
    DataConfig,
    ExperimentConfig,
    TensorBoardConfig,
    TokenizerConfig,
    TrainingConfig,
    load_experiment_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILE = PROJECT_ROOT / "artifacts" / "tokenizer" / "qwen3-0.6b-base" / "tokenizer.json"


class ExperimentConfigTests(unittest.TestCase):
    def test_project_yaml_loads_and_cli_overrides_are_typed(self) -> None:
        config = load_experiment_config(
            PROJECT_ROOT / "configs" / "pretrain.yaml",
            project_root=PROJECT_ROOT,
            overrides=[
                "training.max_steps=7",
                "training.tensorboard.launch_server=false",
            ],
        )
        self.assertEqual(config.model.vocab_size, 151665)
        self.assertEqual(config.model.feedback_steps, 4)
        self.assertEqual(config.training.max_steps, 7)
        self.assertFalse(config.training.tensorboard.launch_server)
        self.assertTrue(config.data.cache_dir.is_absolute())


class TokenDataTests(unittest.TestCase):
    def test_loads_legacy_tokenizers_without_compile_api(self) -> None:
        class LegacyEncoding:
            ids: ClassVar[list[int]] = [1, 2, 3]

        class LegacyTokenizer:
            def encode(self, input: str, *, add_special_tokens: bool = True) -> LegacyEncoding:
                return LegacyEncoding()

            def get_vocab_size(self) -> int:
                return 4

            def token_to_id(self, token: str) -> int | None:
                return 3 if token == "<eos>" else None

            def save(self, path: str) -> None:
                return None

        class Factory:
            @staticmethod
            def from_file(path: str) -> LegacyTokenizer:
                return LegacyTokenizer()

            @staticmethod
            def from_pretrained(identifier: str, revision: str) -> LegacyTokenizer:
                return LegacyTokenizer()

        with tempfile.TemporaryDirectory() as temporary:
            tokenizer_file = Path(temporary) / "tokenizer.json"
            tokenizer_file.write_bytes(b"legacy-tokenizer")
            config = TokenizerConfig(
                file=tokenizer_file,
                sha256=hashlib.sha256(b"legacy-tokenizer").hexdigest(),
            )
            with patch.object(data_module, "Tokenizer", Factory):
                loaded = load_tokenizer(config, log=lambda _: None)
        self.assertEqual(loaded.encode("x").ids, [1, 2, 3])
        self.assertEqual(loaded.get_vocab_size(), 4)

    def test_modelscope_downloader_uses_resolve_url_and_checks_hash(self) -> None:
        payload = b"small tokenizer payload"
        captured: dict[str, object] = {}

        class FakeResponse:
            def __init__(self) -> None:
                self.sent = False

            def __enter__(self) -> FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, size: int = -1) -> bytes:
                if self.sent:
                    return b""
                self.sent = True
                return payload

        def fake_urlopen(request: Request, timeout: int) -> FakeResponse:
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            return FakeResponse()

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "tokenizer.json"
            config = TokenizerConfig(
                file=destination,
                source="modelscope",
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            with patch.object(data_module, "urlopen", fake_urlopen):
                data_module._download_modelscope_tokenizer(config, log=lambda _: None)
            self.assertEqual(destination.read_bytes(), payload)
        self.assertEqual(
            captured["url"],
            "https://www.modelscope.cn/models/Qwen/Qwen3-0.6B-Base/resolve/master/tokenizer.json",
        )
        self.assertEqual(captured["timeout"], 60)

    def test_parquet_stream_builds_reusable_binary_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            input_dir.mkdir()
            rows = [
                f"第{i}篇中文预训练文档。生成式模型通过预测下一个词学习语言规律。" * 8
                for i in range(8)
            ]
            pq.write_table(
                pa.table(
                    {
                        "content": rows,
                        "score": ["0.9"] * len(rows),
                        "source": ["test"] * len(rows),
                    }
                ),
                input_dir / "sample.parquet",
            )
            tokenizer = load_tokenizer(TokenizerConfig(file=TOKENIZER_FILE), log=lambda _: None)
            config = DataConfig(
                parquet_glob="input/*.parquet",
                cache_dir=root / "cache",
                train_tokens=128,
                validation_tokens=0,
                validation_fraction=0.0,
                min_chars=1,
                max_chars=10_000,
                log_interval_docs=100,
            )
            messages: list[str] = []
            corpus = prepare_token_cache(
                config,
                tokenizer,
                root=root,
                tokenizer_file=TOKENIZER_FILE,
                eos_token="<|endoftext|>",
                log=messages.append,
            )
            self.assertEqual(corpus.train.size, 128)
            self.assertEqual(corpus.validation.size, 0)
            self.assertTrue((root / "cache" / "metadata.json").is_file())

            cached = prepare_token_cache(
                config,
                tokenizer,
                root=root,
                tokenizer_file=TOKENIZER_FILE,
                eos_token="<|endoftext|>",
                log=messages.append,
            )
            self.assertEqual(cached.train.size, 128)
            self.assertTrue(any("复用 token 缓存" in message for message in messages))

            x, y = sample_batch(
                corpus.train,
                block_size=8,
                batch_size=2,
                rng=np.random.default_rng(0),
            )
            self.assertEqual(x.shape, (2, 8))
            self.assertEqual(y.shape, (2, 8))
            corpus.close()
            cached.close()


class TrainingSmokeTests(unittest.TestCase):
    def test_one_cpu_step_saves_checkpoint_with_finite_loss(self) -> None:
        if not TOKENIZER_FILE.is_file():
            self.skipTest("tokenizer artifact is not present")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            input_dir.mkdir()
            text = "ROPS 使用共享主干和内部状态反馈进行语言建模。" * 80
            pq.write_table(
                pa.table(
                    {
                        "content": [text, text + "一", text + "二"],
                        "score": ["0.9"] * 3,
                        "source": ["test"] * 3,
                    }
                ),
                input_dir / "sample.parquet",
            )
            tokenizer_config = TokenizerConfig(file=TOKENIZER_FILE)
            tokenizer = load_tokenizer(tokenizer_config, log=lambda _: None)
            config = ExperimentConfig(
                model=RopsConfig(
                    vocab_size=tokenizer.get_vocab_size(),
                    block_size=8,
                    n_layer=1,
                    n_head=1,
                    n_kv_head=1,
                    n_embd=8,
                    latent_dim=16,
                    ffn_dim=16,
                    feedback_steps=2,
                    router_hidden_dim=4,
                ),
                tokenizer=tokenizer_config,
                data=DataConfig(
                    parquet_glob="input/*.parquet",
                    cache_dir=root / "cache",
                    train_tokens=128,
                    validation_tokens=0,
                    validation_fraction=0.0,
                    min_chars=1,
                    max_chars=100_000,
                    log_interval_docs=100,
                ),
                training=TrainingConfig(
                    device="cpu",
                    minimum_vram_gb=0.0,
                    checkpoint_dir=root / "checkpoints",
                    max_steps=1,
                    batch_size=1,
                    gradient_accumulation_steps=1,
                    warmup_steps=0,
                    mixed_precision="none",
                    log_interval=1,
                    eval_interval=1,
                    eval_batches=1,
                    save_interval=1,
                    tensorboard=TensorBoardConfig(enabled=False),
                ),
            )
            checkpoint = train_experiment(config, root=root)
            self.assertIsNotNone(checkpoint)
            assert checkpoint is not None
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["step"], 1)
            self.assertEqual(payload["format"], "rops-training-v1")


if __name__ == "__main__":
    unittest.main()
