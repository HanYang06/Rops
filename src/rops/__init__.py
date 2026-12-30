"""ROPS：用一个小项目边写边学 PyTorch。"""

from .config import RopsConfig
from .rops import RopsModel, RopsOutput
from .training_config import ExperimentConfig

__all__ = ["ExperimentConfig", "RopsConfig", "RopsModel", "RopsOutput", "main"]


def main() -> None:
    """启动 ROPS 的 YAML 预训练入口。"""
    from .train import main as run

    run()
