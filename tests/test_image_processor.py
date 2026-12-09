from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.testing import assert_close
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

from qwentorch.data.image_processor import OFFICIAL_MAX_PIXELS, OFFICIAL_MIN_PIXELS, load_image
from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import pack_images_for_reference


# A partly transparent 150 x 260 image against three budgets: it must grow, shrink, and only round to whole image tokens.
@pytest.mark.parametrize(("min_pixels", "max_pixels"), [(OFFICIAL_MIN_PIXELS, OFFICIAL_MAX_PIXELS), (1024, 16384), (1024, 1 << 20)])
def test_matches_reference(tmp_path: Path, config: Qwen4ConfigType, min_pixels: int, max_pixels: int) -> None:
    vision_config = config.vision_config
    path = tmp_path / "noise.png"
    Image.frombytes("RGBA", (260, 150), bytes(torch.randint(0, 256, (150, 260, 4), dtype=torch.uint8).flatten().tolist())).save(path)
    # The official preprocessor_config.json, apart from the pixel budget under test.
    reference_processor = Qwen2VLImageProcessorPil(
        size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
        patch_size=vision_config.patch_size,
        temporal_patch_size=vision_config.temporal_patch_size,
        merge_size=vision_config.spatial_merge_size,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )

    theirs = reference_processor(Image.open(path), return_tensors="pt")
    our_patches, our_grid = pack_images_for_reference([load_image(path, vision_config, min_pixels, max_pixels)], vision_config)

    assert torch.equal(our_grid, theirs["image_grid_thw"])
    assert_close(our_patches, theirs["pixel_values"])
