"""Joins the vision tower and language model by splicing image features in at image-token positions."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.decoding_cache import DecodingCacheType
from qwentorch.model.text_model import TextModel
from qwentorch.model.vision_encoder import VisionEncoder
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4ConfigType


def mixed_sequence_positions(is_image_token: Tensor, token_grids: Sequence[tuple[int, int]]) -> Tensor:
    """Places every token of a text-and-image sequence on the time, height and width axes.

    Text counts up by one on all three axes at once. An image stays at one moment in time while its tokens count
    rows on the height axis and columns on the width axis. Text then resumes past the image's longer side.

    Args:
        is_image_token: (batch, sequence).
        token_grids: (rows, columns) of each image's tokens, in the order the images appear, batch row by batch row.

    Returns:
        Positions (3, batch, sequence).
    """
    device = is_image_token.device
    offset_in_image = torch.zeros(3, *is_image_token.shape, dtype=torch.long, device=device)
    step = (~is_image_token).long()
    if token_grids:
        offsets, steps = [], []
        for rows, columns in token_grids:
            row, column = torch.meshgrid(torch.arange(rows, device=device), torch.arange(columns, device=device), indexing="ij")
            offsets.append(torch.stack((torch.zeros_like(row), row, column)).flatten(1))
            # Only an image's last token steps forward, so all of its tokens share one starting position.
            steps.append(F.pad(torch.tensor([max(rows, columns)], device=device), (rows * columns - 1, 0)))
        offset_in_image[:, is_image_token] = torch.cat(offsets, dim=1)
        step[is_image_token] = torch.cat(steps)
    return step.cumsum(-1) - step + offset_in_image


class MultimodalModel(nn.Module):
    """The model body: the language model reads a sequence in which image tokens carry the vision tower's output."""

    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        self.image_token_id = config.image_token_id
        self.visual = VisionEncoder(config.vision_config)
        self.language_model = TextModel(config.text_config)

    def initial_cache(self, batch_size: int) -> DecodingCacheType:
        """What generation carries from step to step, before any token."""
        return DecodingCacheType(
            layers=self.language_model.initial_state(batch_size), next_position=torch.zeros(batch_size, dtype=torch.long, device=self.language_model.embed_tokens.weight.device)
        )

    def forward(
        self, token_ids: Tensor, images: Sequence[Tensor] = (), cache: DecodingCacheType | None = None, output_embedding: Tensor | None = None
    ) -> tuple[Tensor, Tensor, list[IndexerTraceType], Tensor, Tensor | None, Tensor, Tensor]:
        """Encodes the images, then runs the decoder stack over text and images together.

        Args:
            token_ids: (batch, sequence). Each image is held open by one image token per token of its grid, see `VisionEncoder.forward`.
            images: (channels, height, width) each, in the order their tokens appear, batch row by batch row.
            cache: Given, `token_ids` are only the tokens that follow those it has seen, and it is updated in place.
            output_embedding: (vocab_size, hidden_size): the output head's weight, see `TextModel.forward`.

        Returns:
            See `TextModel.forward`. Then what the decoder stack read: the embeddings (batch, sequence, hidden_size),
            image features in place, and their positions (3, batch, sequence).

        Raises:
            ValueError: The image tokens do not match the images.
        """
        is_image_token = token_ids == self.image_token_id
        image_tokens = [self.visual(image) for image in images]
        image_token_count = sum(grid.shape[0] * grid.shape[1] for grid in image_tokens)
        if is_image_token.sum() != image_token_count:
            raise ValueError(f"the sequence holds {is_image_token.sum()} image tokens, the images need {image_token_count}")

        embeddings = self.language_model.embed_tokens(token_ids)
        if image_tokens:
            embeddings = embeddings.masked_scatter(is_image_token[..., None], torch.cat([grid.flatten(0, 1) for grid in image_tokens]))
        token_grids = [(grid.shape[0], grid.shape[1]) for grid in image_tokens]
        if cache is None:
            position_ids = mixed_sequence_positions(is_image_token, token_grids)
        else:
            # Placed as if one more text token followed: its position is where the next call resumes.
            position_ids = mixed_sequence_positions(F.pad(is_image_token, (0, 1)), token_grids) + cache.next_position[:, None]
            cache.next_position, position_ids = position_ids[0, :, -1], position_ids[..., :-1]
        return *self.language_model(embeddings, position_ids, token_ids, cache.layers if cache else None, output_embedding), embeddings, position_ids
