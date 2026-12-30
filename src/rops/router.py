"""内部反馈循环的退出路由。

路由只决定“当前这一步是否已经可以交给外部输出头”。它不直接解码 token，
也不维护另一份模型状态。
"""

from __future__ import annotations

import torch
from torch import nn


class ExitRouter(nn.Module):
    """两层逐位置路由器，输出停止内部循环的 logit。

    输入和输出都保持逐位置语义，因此训练时整条序列可以一次并行计算。
    默认负偏置让模型一开始倾向于继续内部计算，而不是立刻退出。
    """

    def __init__(
        self,
        n_embd: int,
        hidden_dim: int | None = None,
        *,
        initial_stop_bias: float = -2.0,
    ) -> None:
        super().__init__()
        hidden = hidden_dim if hidden_dim is not None else max(8, n_embd // 2)
        self.norm = nn.RMSNorm(n_embd)
        self.fc1 = nn.Linear(n_embd, hidden)
        self.activation = nn.SiLU()
        self.fc2 = nn.Linear(hidden, 1)

        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.fc2.bias, initial_stop_bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """把 ``[..., C]`` 的隐藏状态映射成 ``[...]`` 的停止 logit。"""
        projected = self.fc1(self.norm(hidden))
        return self.fc2(self.activation(projected)).squeeze(-1)
