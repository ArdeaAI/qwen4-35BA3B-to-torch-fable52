"""Joins the vision tower and language model by splicing image features in at image-token positions."""

from torch import Tensor, nn

from qwentorch.model.text_model import TextModel
from qwentorch.types.model_config import Qwen4ConfigType


class MultimodalModel(nn.Module):
    """The model body. Text only so far."""

    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        self.language_model = TextModel(config.text_config)

    def forward(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """See `TextModel.forward`."""
        return self.language_model(token_ids)
