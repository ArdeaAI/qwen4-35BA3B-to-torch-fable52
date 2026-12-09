"""The transformers reference implementation, built from the same config files as ours. Tests only: `qwentorch` never imports transformers."""

import json
import re
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

from qwentorch.types.model_config import Qwen4VisionConfigType

CONFIGS_DIRECTORY = Path(__file__).parent.parent / "configs"
_SHARD_OF_TABLE = re.compile(r"\.shard_\d+\.weight$")


def load_oracle_config(config_name: str) -> Qwen4MoeConfig:
    return Qwen4MoeConfig(**json.loads((CONFIGS_DIRECTORY / f"{config_name}.json").read_text()))


def load_oracle_text_config(config_name: str) -> Qwen4MoeTextConfig:
    text_config = load_oracle_config(config_name).text_config
    assert isinstance(text_config, Qwen4MoeTextConfig)
    return text_config


def load_oracle_vision_config(config_name: str) -> Qwen4MoeVisionConfig:
    vision_config = load_oracle_config(config_name).vision_config
    assert isinstance(vision_config, Qwen4MoeVisionConfig)
    return vision_config


def load_checkpoint_tensor_shapes() -> dict[str, list[int]]:
    """Tensor names and shapes of the official checkpoint.

    The checkpoint saves each n-gram table as row shards; they are merged here into the single table a model holds in memory.
    """
    shapes: dict[str, list[int]] = {}
    for name, shape in json.loads((Path(__file__).parent / "fixtures/qwen4-35b-a3b-tensor-shapes.json").read_text()).items():
        if _SHARD_OF_TABLE.search(name):
            table = _SHARD_OF_TABLE.sub(".weight", name)
            shapes[table] = [shapes.get(table, [0])[0] + shape[0], shape[1]]
        else:
            shapes[name] = shape
    return shapes


def pack_images_for_reference(images: Sequence[Tensor], vision_config: Qwen4VisionConfigType) -> tuple[Tensor, Tensor]:
    """Converts our (channels, height, width) images to the reference's input: all patches flattened into one list, and each image's (frames, rows, columns) of patches."""
    processor = Qwen2VLImageProcessorPil()
    packed = [processor.patchify(image.numpy(), vision_config.patch_size, vision_config.spatial_merge_size, vision_config.temporal_patch_size) for image in images]
    return torch.cat([torch.from_numpy(patches) for patches, _, _ in packed]), torch.tensor([[1, rows, columns] for _, rows, columns in packed])


def share_random_weights(theirs: nn.Module, ours: nn.Module) -> None:
    """Randomizes the reference module's weights, then loads them into ours.

    A reference module built on its own starts from zeros or uninitialized memory, hence the randomizing.
    The load is strict, so it also proves our parameter names and shapes match the reference.
    """
    for parameter in theirs.parameters():
        nn.init.uniform_(parameter, -0.5, 0.5)
    ours.load_state_dict(theirs.state_dict())
