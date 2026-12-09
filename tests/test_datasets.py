import json
import re
from functools import partial
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader

from qwentorch.data import datasets
from qwentorch.data.datasets import ImageCaptionDataset, TextWindowDataset, collate, prepare_shapes, prepare_tiny_stories, token_stream
from qwentorch.data.tokenizer import SampleEncoder, Tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.batch import IGNORED_LABEL, SampleType
from qwentorch.types.model_config import Qwen4ConfigType


def test_text_windows_sit_side_by_side() -> None:
    dataset = TextWindowDataset(torch.arange(10, dtype=torch.int32), window_length=4)

    assert [dataset[index].token_ids.tolist() for index in range(len(dataset))] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert dataset[0].is_target.all()


def test_collate_pads_at_the_end_and_never_targets_padding() -> None:
    samples = [
        SampleType(token_ids=torch.tensor([5, 6, 7]), is_target=torch.tensor([False, True, True]), images=[]),
        SampleType(token_ids=torch.tensor([8]), is_target=torch.tensor([True]), images=[]),
    ]

    batch = collate(samples, padding_token_id=0)

    assert batch.token_ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch.labels.tolist() == [[IGNORED_LABEL, 6, 7], [8, IGNORED_LABEL, IGNORED_LABEL]]


def test_tiny_stories_are_tokenized_once_without_the_cut_off_story(tmp_path: Path, tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    downloads = []

    def fake_download(url: str, destination: Path, byte_limit: int) -> Path:
        downloads.append(byte_limit)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("Once upon a time.\n<|endoftext|>\nThe end.\n<|endoftext|>\nOnce up")
        return destination

    monkeypatch.setattr(datasets, "download", fake_download)

    streams = [prepare_tiny_stories(tokenizer, megabytes=1, directory=tmp_path) for _ in range(2)]

    assert tokenizer.decode(streams[0].tolist()) == "Once upon a time.<|endoftext|>The end.<|endoftext|>"
    assert torch.equal(streams[0], streams[1])
    assert downloads == [2**20]


def test_shapes_are_drawn_once_with_captions(tmp_path: Path) -> None:
    captions_path = prepare_shapes(image_count=12, image_side=64, directory=tmp_path)
    drawn_at = captions_path.stat().st_mtime_ns
    records = [json.loads(line) for line in captions_path.read_text().splitlines()]

    assert prepare_shapes(image_count=12, image_side=64, directory=tmp_path).stat().st_mtime_ns == drawn_at
    assert len(records) == 12
    for record in records:
        caption = re.fullmatch(r"a (small|large) \w+ (circle|triangle|square) on a (black|white|gray) background", record["text"])
        assert caption is not None
        with Image.open(captions_path.parent / record["image"]) as image:
            # One flat shape on a flat background, whose color shows in the corner.
            assert image.size == (64, 64) and len(image.getcolors() or ()) == 2
            assert image.getpixel((0, 0)) == {"black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128)}[caption[3]]


def test_a_mixed_batch_runs_through_the_model(
    tmp_path: Path, tokenizer: Tokenizer, encoder: SampleEncoder, ported_model: ConditionalGenerationModel, config: Qwen4ConfigType
) -> None:
    captioned_images = ImageCaptionDataset(prepare_shapes(image_count=3, image_side=64, directory=tmp_path), encoder)
    text_windows = TextWindowDataset(token_stream(["Once upon a time there was a tiny model."], tokenizer), window_length=5)
    loader = DataLoader(ConcatDataset([captioned_images, text_windows]), batch_size=5, collate_fn=partial(collate, padding_token_id=tokenizer.end_of_text_id))

    batch = next(iter(loader))
    with torch.no_grad():
        logits, *_ = ported_model(batch.token_ids, batch.images)

    assert len(batch.images) == 3
    assert (batch.token_ids == config.image_token_id).sum() == 3 * 4
    assert logits.shape == (*batch.labels.shape, config.text_config.vocab_size)
