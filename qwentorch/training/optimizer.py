"""Optimizer and learning-rate schedule construction."""

import math

import torch
from torch import nn

from qwentorch.types.training_config import TrainingConfigType

_FINAL_SHARE_OF_PEAK = 0.1


def build_optimizer(model: nn.Module, config: TrainingConfigType) -> torch.optim.AdamW:
    """AdamW, with weight decay on weight matrices only.

    Embedding tables, norm gains and other vectors are spared. Decay would pull an embedding row toward zero on every step,
    including the many steps on which its token or n-gram does not appear.
    """
    embedding_tables = {id(module.weight) for module in model.modules() if isinstance(module, nn.Embedding)}
    decayed, spared = [], []
    for parameter in model.parameters():
        (decayed if parameter.ndim >= 2 and id(parameter) not in embedding_tables else spared).append(parameter)
    groups = [{"params": decayed, "weight_decay": config.weight_decay}, {"params": spared, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=(0.9, 0.95))


def learning_rate_at(step: int, config: TrainingConfigType) -> float:
    """Linear warm-up to the peak rate, then a cosine decay to a tenth of it.

    Args:
        step: Counted from 1.
        config: Sets the peak, the warm-up length and the run length.
    """
    if step <= config.warmup_step_count:
        return config.learning_rate * step / config.warmup_step_count
    progress = (step - config.warmup_step_count) / max(config.step_count - config.warmup_step_count, 1)
    return config.learning_rate * (_FINAL_SHARE_OF_PEAK + (1 - _FINAL_SHARE_OF_PEAK) * 0.5 * (1 + math.cos(math.pi * progress)))
