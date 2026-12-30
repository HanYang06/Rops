"""ROPS 模型配置。

配置只描述结构与训练时不会改变的超参数；权重和运行状态不放在这里。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RouterMode = Literal["fixed", "soft"]


@dataclass(frozen=True, slots=True)
class RopsConfig:
    """共享主干、反馈接口和退出路由的配置。

    主干使用现代 decoder 的常见组件，而不是 GPT-2 的学习式绝对位置嵌入和
    GELU MLP。``latent_dim`` 是每个位置返回给输入端的状态宽度；不指定时取
    主干宽度的两倍，使内部反馈接口比外部 token 嵌入更宽。
    """

    vocab_size: int
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2
    n_embd: int = 384
    latent_dim: int | None = None
    ffn_dim: int | None = None
    dropout: float = 0.0
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    feedback_steps: int = 4
    router_mode: RouterMode = "fixed"
    router_hidden_dim: int | None = None
    router_initial_stop_bias: float = -2.0
    feedback_scale_init: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size 必须大于 0。")
        if self.block_size <= 0:
            raise ValueError("block_size 必须大于 0。")
        if self.n_layer <= 0:
            raise ValueError("n_layer 必须大于 0。")
        if self.n_head <= 0 or self.n_kv_head <= 0:
            raise ValueError("n_head 和 n_kv_head 必须大于 0。")
        if self.n_embd <= 0:
            raise ValueError("n_embd 必须大于 0。")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd 必须能被 n_head 整除。")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head 必须能被 n_kv_head 整除，才能共享 K/V 头。")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 之间。")
        if self.feedback_steps <= 0:
            raise ValueError("feedback_steps 必须大于 0。")
        if self.router_mode not in ("fixed", "soft"):
            raise ValueError("router_mode 只能是 'fixed' 或 'soft'。")
        if self.latent_dim is not None and self.latent_dim <= 0:
            raise ValueError("latent_dim 必须大于 0 或为 None。")
        if self.ffn_dim is not None and self.ffn_dim <= 0:
            raise ValueError("ffn_dim 必须大于 0 或为 None。")
        if self.router_hidden_dim is not None and self.router_hidden_dim <= 0:
            raise ValueError("router_hidden_dim 必须大于 0 或为 None。")
        if self.rope_theta <= 0.0:
            raise ValueError("rope_theta 必须大于 0。")
        if self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps 必须大于 0。")

    @property
    def resolved_latent_dim(self) -> int:
        """内部返回状态的实际宽度。"""
        return self.latent_dim if self.latent_dim is not None else 2 * self.n_embd

    @property
    def resolved_ffn_dim(self) -> int:
        """SwiGLU 中间宽度；默认按 Llama 风格取约 8/3 倍并对齐到 64。"""
        if self.ffn_dim is not None:
            return self.ffn_dim
        raw = max(64, (8 * self.n_embd + 2) // 3)
        return ((raw + 63) // 64) * 64
