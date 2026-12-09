import json
import re
from functools import partial
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader

from qwentorch.data import datasets
from qwentorch.data.datasets import (
    ConversationDataset,
    ImageCaptionDataset,
    TextWindowDataset,
    collate,
    endless_batches,
    prepare_shape_conversations,
    prepare_shapes,
    prepare_story_conversations,
    prepare_tiny_stories,
    token_stream,
)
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


def test_endless_batches_reshuffle_each_pass_and_refuse_a_dataset_too_small() -> None:
    windows = TextWindowDataset(torch.arange(12, dtype=torch.int32), window_length=1)

    batches = endless_batches(windows, batch_size=6, padding_token_id=0, generator=torch.Generator().manual_seed(0))
    first_pass, second_pass = (next(batches).token_ids.flatten().tolist() for _ in range(2))

    # Twelve windows fill two batches a pass, and the third batch opens a new one.
    assert sorted(first_pass + second_pass) == list(range(12))
    assert sorted(next(batches).token_ids.flatten().tolist()) != sorted(first_pass)
    with pytest.raises(ValueError, match="holds 12 samples, a batch needs 13"):
        endless_batches(windows, batch_size=13, padding_token_id=0, generator=torch.Generator())


def test_each_story_becomes_its_first_sentence_to_continue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stories = ['Lily found a shiny stone. "Look!" she said to Tom. He smiled.', '"Can I come?" asked the little robot. Mom said yes.']
    stories += ['Tom said, "Look at that." Lily looked.', "One sentence only."]

    def fake_download(url: str, destination: Path, byte_limit: int) -> Path:
        destination.write_text("".join(f"{story}\n<|endoftext|>\n" for story in stories) + "Once up")
        return destination

    monkeypatch.setattr(datasets, "download", fake_download)

    conversations_path = prepare_story_conversations(megabytes=1, directory=tmp_path)
    written_at = conversations_path.stat().st_mtime_ns
    conversations = [json.loads(line)["messages"] for line in conversations_path.read_text().splitlines()]

    assert prepare_story_conversations(megabytes=1, directory=tmp_path).stat().st_mtime_ns == written_at
    assert conversations == [
        [
            {"role": "user", "content": [{"text": "Continue this story: Lily found a shiny stone."}]},
            {"role": "assistant", "content": [{"text": '"Look!" she said to Tom. He smiled.'}]},
        ],
        [{"role": "user", "content": [{"text": 'Continue this story: "Can I come?" asked the little robot.'}]}, {"role": "assistant", "content": [{"text": "Mom said yes."}]}],
        [{"role": "user", "content": [{"text": 'Continue this story: Tom said, "Look at that."'}]}, {"role": "assistant", "content": [{"text": "Lily looked."}]}],
    ]


def test_each_shape_becomes_five_questions_whose_answers_its_caption_holds(tmp_path: Path) -> None:
    conversations_path = prepare_shape_conversations(image_count=3, image_side=64, directory=tmp_path)
    written_at = conversations_path.stat().st_mtime_ns
    captions = [json.loads(line) for line in (conversations_path.parent / "captions.jsonl").read_text().splitlines()]
    conversations = [json.loads(line)["messages"] for line in conversations_path.read_text().splitlines()]

    assert prepare_shape_conversations(image_count=3, image_side=64, directory=tmp_path).stat().st_mtime_ns == written_at
    assert len(conversations) == 3 * 5
    for index, (request, reply) in enumerate(conversations):
        caption = captions[index // 5]
        image, question = request["content"]
        attributes = re.fullmatch(r"a (\w+) (\w+) (\w+) on a (\w+) background", caption["text"])
        assert attributes is not None
        answers = [caption["text"], *attributes.groups()]
        assert image == {"image": caption["image"]}
        assert question["text"] == ["What is in the image?", "How big is the shape?", "What color is the shape?", "What shape is it?", "What color is the background?"][index % 5]
        assert reply["content"] == [{"text": answers[index % 5]}]


def test_a_conversation_targets_only_the_reply_and_is_cut_at_the_limit(tmp_path: Path, tokenizer: Tokenizer, encoder: SampleEncoder) -> None:
    conversations_path = prepare_shape_conversations(image_count=1, image_side=64, directory=tmp_path)
    caption = json.loads((conversations_path.parent / "captions.jsonl").read_text())["text"]

    whole = ConversationDataset(conversations_path, encoder, token_limit=100)[0]
    cut = ConversationDataset(conversations_path, encoder, token_limit=len(whole.token_ids) - 3)[0]

    # A 64-pixel image is two rows of two image tokens.
    assert tokenizer.decode(whole.token_ids.tolist()) == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|>{'<|image_pad|>' * 4}<|vision_end|>What is in the image?<|im_end|>\n"
        f"<|im_start|>assistant\n<think></think>{caption}<|im_end|>\n"
    )
    assert tokenizer.decode(whole.token_ids[whole.is_target].tolist()) == f"{caption}<|im_end|>"
    assert [tuple(image.shape) for image in whole.images] == [(3, 64, 64)]
    assert (cut.token_ids.tolist(), cut.is_target.tolist()) == (whole.token_ids[:-3].tolist(), whole.is_target[:-3].tolist())
