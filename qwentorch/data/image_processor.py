"""Image preprocessing: resize to a whole number of image tokens and normalize into vision-tower input."""

import math
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from qwentorch.types.model_config import Qwen4VisionConfigType

# The official preprocessor's pixel budget per image: 64 to 16,384 image tokens.
OFFICIAL_MIN_PIXELS = 256 * 256
OFFICIAL_MAX_PIXELS = 4096 * 4096


def fit_to_token_grid(height: int, width: int, token_side: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Picks the size to resize an image to: sides in whole image tokens, area within budget, shape roughly kept.

    Args:
        height: The image's height in pixels.
        width: The image's width in pixels.
        token_side: Pixels along one side of an image token.
        min_pixels: Smallest area to resize to.
        max_pixels: Largest area to resize to.

    Raises:
        ValueError: The image is too elongated to keep its shape within the budget.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"an image of {height} x {width} pixels is more than 200 times longer than wide")
    fitted_height, fitted_width = round(height / token_side) * token_side, round(width / token_side) * token_side
    if fitted_height * fitted_width > max_pixels:
        shrink = math.sqrt(height * width / max_pixels)
        return max(token_side, math.floor(height / shrink / token_side) * token_side), max(token_side, math.floor(width / shrink / token_side) * token_side)
    if fitted_height * fitted_width < min_pixels:
        grow = math.sqrt(min_pixels / (height * width))
        return math.ceil(height * grow / token_side) * token_side, math.ceil(width * grow / token_side) * token_side
    return fitted_height, fitted_width


def load_image(path: Path, config: Qwen4VisionConfigType, min_pixels: int = OFFICIAL_MIN_PIXELS, max_pixels: int = OFFICIAL_MAX_PIXELS) -> Tensor:
    """Reads an image file into vision-tower input.

    Args:
        path: The image file.
        config: Sets how many pixels one image token covers.
        min_pixels: Smallest area to resize to.
        max_pixels: Largest area to resize to, which caps the image's token count.

    Returns:
        Pixels (channels, height, width) in [-1, 1], see `VisionEncoder.forward`.
    """
    with Image.open(path) as image_file:
        # Transparency shows a white background, as in the official preprocessor.
        image = Image.alpha_composite(Image.new("RGBA", image_file.size, "white"), image_file.convert("RGBA")).convert("RGB")
    height, width = fit_to_token_grid(image.height, image.width, config.patch_size * config.spatial_merge_size, min_pixels, max_pixels)
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    pixels = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8).view(height, width, 3)
    return pixels.permute(2, 0, 1) / 127.5 - 1
