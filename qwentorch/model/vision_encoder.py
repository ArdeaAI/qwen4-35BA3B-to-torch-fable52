"""Vision tower: patch embedding, transformer blocks, patch merger into the text hidden size.

An image is cut into square patches. Every block lets each patch attend to all the others.
The merger then joins each square of neighbouring patches into one image token for the language model.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.activations import ACTIVATIONS
from qwentorch.model.rotary_embedding import apply_rotary_embedding
from qwentorch.types.model_config import Qwen4VisionConfigType

# Both absent from the official config: the reference's default and a value it hard-codes.
_ROTARY_THETA = 10000.0
_LAYER_NORM_EPS = 1e-6


class PatchEmbedding(nn.Module):
    """Embeds each patch with one linear map, written as a convolution that steps a whole patch at a time."""

    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        self.frames_per_patch = config.temporal_patch_size
        patch_shape = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=patch_shape, stride=patch_shape)

    def forward(self, image: Tensor) -> Tensor:
        """Embeds an image (channels, height, width) as patches (rows, columns, hidden_size)."""
        # A patch spans several video frames. A still image is the same frame repeated.
        clip = image.unsqueeze(1).expand(-1, self.frames_per_patch, -1, -1)
        return self.proj(clip).squeeze(1).permute(1, 2, 0)


class VisionAttention(nn.Module):
    """Self-attention among the patches of one image."""

    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        self.heads = config.num_heads
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        query, key, value = self.qkv(states).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)
        query, key = apply_rotary_embedding(query, cos, sin, heads_axis=1), apply_rotary_embedding(key, cos, sin, heads_axis=1)
        attended = F.scaled_dot_product_attention(query, key, value)
        return self.proj(attended.transpose(1, 2).flatten(-2))


class VisionFeedForward(nn.Module):
    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        self.activation = ACTIVATIONS[config.hidden_act]
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, states: Tensor) -> Tensor:
        return self.linear_fc2(self.activation(self.linear_fc1(states)))


class VisionBlock(nn.Module):
    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=_LAYER_NORM_EPS)
        self.attn = VisionAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=_LAYER_NORM_EPS)
        self.mlp = VisionFeedForward(config)

    def forward(self, states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        states = states + self.attn(self.norm1(states), cos, sin)
        return states + self.mlp(self.norm2(states))


class PatchMerger(nn.Module):
    """Joins each square of neighbouring patches into one token as wide as the language model's hidden state."""

    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        self.square_side = config.spatial_merge_size
        square_size = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=_LAYER_NORM_EPS)
        self.linear_fc1 = nn.Linear(square_size, square_size)
        self.linear_fc2 = nn.Linear(square_size, config.out_hidden_size)

    def forward(self, patches: Tensor) -> Tensor:
        """Merges patches (rows, columns, hidden_size) into tokens (rows / side, columns / side, out_hidden_size)."""
        rows, columns, _ = patches.shape
        squares = self.norm(patches).unflatten(0, (rows // self.square_side, self.square_side)).unflatten(2, (columns // self.square_side, self.square_side))
        return self.linear_fc2(F.gelu(self.linear_fc1(squares.transpose(1, 2).flatten(2))))


class VisionEncoder(nn.Module):
    """One image in, a grid of image tokens out. Images differ in size, so each goes through on its own."""

    inv_freq: Tensor

    def __init__(self, config: Qwen4VisionConfigType) -> None:
        super().__init__()
        head_dim = config.hidden_size // config.num_heads
        self.pixels_per_token_side = config.patch_size * config.spatial_merge_size
        self.patch_embed = PatchEmbedding(config)
        # An embedding table by name and shape, to match the checkpoint. It is read as a square grid of learned positions.
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = nn.ModuleList(VisionBlock(config) for _ in range(config.depth))
        self.merger = PatchMerger(config)
        # Half of a head's rotation pairs turn with the patch's row and half with its column, so each axis gets a quarter of the dimensions as frequencies.
        self.register_buffer("inv_freq", 1.0 / (_ROTARY_THETA ** (torch.arange(0, head_dim // 2, 2) / (head_dim // 2))), persistent=False)

    def _learned_positions(self, rows: int, columns: int) -> Tensor:
        """The learned position grid stretched over this image's patch grid: (rows, columns, hidden_size)."""
        side = math.isqrt(self.pos_embed.num_embeddings)
        learned_grid = self.pos_embed.weight.T.unflatten(-1, (side, side))
        return F.interpolate(learned_grid[None], size=(rows, columns), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)

    def _rotations(self, rows: int, columns: int) -> tuple[Tensor, Tensor]:
        """Cosines and sines that rotate attention queries and keys by patch row and column, each (1, rows * columns, head_dim)."""
        row_angles = torch.arange(rows, device=self.inv_freq.device)[:, None, None] * self.inv_freq
        column_angles = torch.arange(columns, device=self.inv_freq.device)[None, :, None] * self.inv_freq
        angles = torch.cat((row_angles.expand(-1, columns, -1), column_angles.expand(rows, -1, -1)), dim=-1).flatten(0, 1)[None]
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    def forward(self, image: Tensor) -> Tensor:
        """Encodes one image.

        Args:
            image: (channels, height, width), with height and width multiples of `patch_size * spatial_merge_size`.

        Returns:
            Image tokens (height / patch_size / spatial_merge_size, width / patch_size / spatial_merge_size, out_hidden_size).

        Raises:
            ValueError: The image does not divide into whole image tokens.
        """
        if image.shape[-2] % self.pixels_per_token_side or image.shape[-1] % self.pixels_per_token_side:
            raise ValueError(f"image sides {tuple(image.shape[-2:])} must be multiples of {self.pixels_per_token_side}")
        patches = self.patch_embed(image)
        rows, columns, _ = patches.shape
        # The blocks see a batch of one image.
        states = (patches + self._learned_positions(rows, columns)).flatten(0, 1)[None]
        cos, sin = self._rotations(rows, columns)
        for block in self.blocks:
            states = block(states, cos, sin)
        return self.merger(states[0].unflatten(0, (rows, columns)))
