"""ROPS 的现代小型语言模型主干与内部反馈接口。

这里没有 GPT-2 的绝对位置嵌入、GELU 前馈网络或手写注意力矩阵。共享主干使用
RoPE、RMSNorm、SwiGLU 和分组查询注意力，并通过 PyTorch 的融合缩放点积注意力
执行因果计算。

每个位置有四个接口：

* 外部输入头：token id -> 外部嵌入；
* 内部输入头：返回的隐状态 -> 主干输入；
* 内部输出头：主干隐状态 -> 返回输入端的状态；
* 外部输出头：主干隐状态 -> 词表 logits。

``router_mode='fixed'`` 执行固定次数内部反馈，适合第一轮消融；
``router_mode='soft'`` 让两层路由器以可微方式决定在哪一轮通过外部头输出。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from .config import RopsConfig
from .router import ExitRouter


@dataclass(slots=True)
class RopsOutput:
    """一次 ROPS 前向计算的结果和可观测的路由信息。"""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    exit_probabilities: torch.Tensor | None = None
    expected_internal_steps: torch.Tensor | None = None


class RotaryEmbedding(nn.Module):
    """预计算 RoPE 的 cos/sin；它只描述相对位置，不增加可训练参数。"""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, max_positions: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE 需要偶数 head_dim。")
        inverse_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_positions, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_freq)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos", embedding.cos(), persistent=False)
        self.register_buffer("sin", embedding.sin(), persistent=False)

    def forward(self, values: torch.Tensor, seq_len: int) -> torch.Tensor:
        """对 ``[B, H, T, d]`` 应用旋转位置编码。"""
        cos = self.cos[:seq_len].to(dtype=values.dtype)
        sin = self.sin[:seq_len].to(dtype=values.dtype)
        half = values.size(-1) // 2
        rotated = torch.cat((-values[..., half:], values[..., :half]), dim=-1)
        return values * cos + rotated * sin


class GroupedQueryAttention(nn.Module):
    """带 RoPE 和 QK RMSNorm 的分组查询因果注意力。"""

    def __init__(self, config: RopsConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        kv_width = self.n_kv_head * self.head_dim

        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, kv_width, bias=False)
        self.v_proj = nn.Linear(config.n_embd, kv_width, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary = RotaryEmbedding(self.head_dim, config.block_size, config.rope_theta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, seq_len, width = hidden.shape
        query = self.q_proj(hidden).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        key = (
            self.k_proj(hidden).view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        )
        value = (
            self.v_proj(hidden).view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        )

        query = self.q_norm(query)
        key = self.k_norm(key)
        query = self.rotary(query, seq_len)
        key = self.rotary(key, seq_len)

        # enable_gqa 让融合注意力直接读取共享的 K/V 头，避免先物理复制一遍。
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    """Llama 风格门控前馈网络：``down(SiLU(gate(x)) * up(x))``。"""

    def __init__(self, config: RopsConfig) -> None:
        super().__init__()
        width = config.n_embd
        hidden = config.resolved_ffn_dim
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(hidden)) * self.up_proj(hidden)
        return self.dropout(self.down_proj(gated))


class DecoderBlock(nn.Module):
    """Pre-RMSNorm decoder block：注意力与 SwiGLU 都走残差连接。"""

    def __init__(self, config: RopsConfig) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = nn.RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        hidden = hidden + self.feed_forward(self.ffn_norm(hidden))
        return hidden


class RopsModel(nn.Module):
    """带内部隐状态反馈的共享主干语言模型。"""

    def __init__(self, config: RopsConfig) -> None:
        super().__init__()
        self.config = config
        width = config.n_embd
        latent_dim = config.resolved_latent_dim

        self.token_embedding = nn.Embedding(config.vocab_size, width)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.feedback_norm = nn.RMSNorm(latent_dim, eps=config.rms_norm_eps)
        self.feedback_input = nn.Linear(latent_dim, width, bias=False)
        self.feedback_output = nn.Linear(width, latent_dim, bias=False)
        self.feedback_scale = nn.Parameter(
            torch.tensor(config.feedback_scale_init, dtype=torch.float32)
        )

        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layer)])
        self.final_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.external_output = nn.Linear(width, config.vocab_size, bias=False)
        self.router = ExitRouter(
            width,
            config.router_hidden_dim,
            initial_stop_bias=config.router_initial_stop_bias,
        )

        self.apply(self._init_weights)
        self._scale_residual_projections()
        nn.init.constant_(self.router.fc2.bias, config.router_initial_stop_bias)
        if config.tie_embeddings:
            self.external_output.weight = self.token_embedding.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.RMSNorm):
            nn.init.ones_(module.weight)

    def _scale_residual_projections(self) -> None:
        """按模型深度缩小残差投影，降低连续反馈时激活值增长的风险。"""
        std = 0.02 / math.sqrt(2.0 * self.config.n_layer)
        for index in range(len(self.blocks)):
            block = cast(DecoderBlock, self.blocks[index])
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.feed_forward.down_proj.weight, mean=0.0, std=std)

    def num_parameters(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )

    def _run_trunk(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        for index in range(len(self.blocks)):
            hidden = cast(DecoderBlock, self.blocks[index])(hidden)
        return hidden

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> RopsOutput:
        """执行外部输入、内部反馈循环和外部输出。

        外部 token 只在入口编码一次；每一轮反馈把候选隐状态累加后再送入同一
        套主干。固定模式下只计算最后一轮外部 logits。软路由模式同时计算每一轮
        的外部 logits，并用路由器预测的退出概率形成期望输出。
        """
        if idx.ndim != 2:
            raise ValueError("idx 必须是 [batch, seq_len] 的二维整数张量。")
        batch, seq_len = idx.shape
        if seq_len == 0 or seq_len > self.config.block_size:
            raise ValueError(
                f"序列长度必须在 1 到 block_size={self.config.block_size} 之间，收到 {seq_len}。"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets 必须和 idx 形状相同。")

        external = self.embedding_dropout(self.token_embedding(idx))
        state = torch.zeros(
            batch,
            seq_len,
            self.config.resolved_latent_dim,
            dtype=external.dtype,
            device=external.device,
        )
        steps = self.config.feedback_steps
        soft_route = self.config.router_mode == "soft"
        survival = torch.ones(batch, seq_len, dtype=external.dtype, device=external.device)
        logits = torch.zeros(
            batch,
            seq_len,
            self.config.vocab_size,
            dtype=external.dtype,
            device=external.device,
        )
        exit_probabilities: list[torch.Tensor] = []

        for step in range(steps):
            feedback = self.feedback_input(self.feedback_norm(state))
            hidden = self._run_trunk(
                external + self.feedback_scale.to(dtype=feedback.dtype) * feedback
            )
            normalized = self.final_norm(hidden)

            if soft_route:
                step_logits = self.external_output(normalized)
                if step == steps - 1:
                    stop_probability = torch.ones_like(survival)
                else:
                    stop_logit = self.router(hidden)
                    stop_probability = torch.sigmoid(stop_logit)
                exit_mass = survival * stop_probability
                exit_probabilities.append(exit_mass)
                logits = logits + exit_mass.unsqueeze(-1) * step_logits
                survival = survival * (1.0 - stop_probability)
            elif step == steps - 1:
                logits = self.external_output(normalized)

            if step < steps - 1:
                # 内部输出头返回连续候选状态；它不采样，也不经过词表。
                state = state + self.feedback_output(normalized)

        if soft_route:
            probability_tensor = torch.stack(exit_probabilities, dim=-1)
            depths = torch.arange(
                1,
                steps + 1,
                dtype=external.dtype,
                device=external.device,
            )
            expected_steps = (probability_tensor * depths).sum(dim=-1)
        else:
            probability_tensor = F.one_hot(
                torch.full(
                    (batch, seq_len),
                    steps - 1,
                    dtype=torch.long,
                    device=external.device,
                ),
                num_classes=steps,
            ).to(dtype=external.dtype)
            expected_steps = torch.full_like(survival, float(steps))

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return RopsOutput(
            logits=logits,
            loss=loss,
            exit_probabilities=probability_tensor,
            expected_internal_steps=expected_steps,
        )

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """自回归续写；每次外部输出后又成为下一时刻的外部输入 token。"""
        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError("生成输入必须是 [batch, seq_len]，且 seq_len 至少为 1。")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能为负数。")
        if temperature < 0.0:
            raise ValueError("temperature 不能为负数。")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k 必须是正整数或 None。")

        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                conditioned = idx[:, -self.config.block_size :]
                logits = self(conditioned).logits[:, -1, :]
                if temperature == 0.0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = logits / temperature
                    if top_k is not None:
                        k = min(top_k, scaled.size(-1))
                        threshold = torch.topk(scaled, k).values[:, -1:]
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                    probabilities = F.softmax(scaled, dim=-1)
                    next_id = torch.multinomial(probabilities, num_samples=1, generator=generator)
                idx = torch.cat((idx, next_id), dim=1)
            return idx
        finally:
            self.train(was_training)

    def __repr__(self) -> str:
        return f"RopsModel(config={self.config!r})"
