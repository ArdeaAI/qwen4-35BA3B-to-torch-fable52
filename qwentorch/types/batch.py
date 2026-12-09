"""Token sequences ready for the model: one sample, and a padded batch of them."""

from dataclasses import dataclass, replace
from typing import Self

import torch
from torch import Tensor

# Label of a position left out of the loss. PyTorch's cross entropy skips this value by default.
IGNORED_LABEL = -100


@dataclass(frozen=True, kw_only=True)
class SampleType:
    token_ids: Tensor  # (sequence,)
    is_target: Tensor  # (sequence,) bool: whether predicting this token counts toward the loss
    images: list[Tensor]  # (channels, height, width) each, in the order their image tokens appear


@dataclass(frozen=True, kw_only=True)
class BatchType:
    token_ids: Tensor  # (batch, sequence), shorter sequences padded at the end
    labels: Tensor  # (batch, sequence): the token id where it is a target, IGNORED_LABEL elsewhere
    images: list[Tensor]  # every sample's images, batch row by batch row

    def to(self, device: torch.device) -> Self:
        return replace(self, token_ids=self.token_ids.to(device), labels=self.labels.to(device), images=[image.to(device) for image in self.images])
