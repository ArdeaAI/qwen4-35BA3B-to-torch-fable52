"""Dataset fetching and preparation under `./datasets`, and batching."""

import json
import random
import re
from collections.abc import Iterator, Sequence, Sized
from functools import partial
from itertools import chain, repeat
from pathlib import Path
from typing import cast

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from qwentorch.data.download import DATASETS_DIRECTORY, download
from qwentorch.data.tokenizer import SampleEncoder, Tokenizer
from qwentorch.types.batch import IGNORED_LABEL, BatchType, SampleType
from qwentorch.types.chat import ChatMessageType, ReasoningEffortType

# No conversation here carries reasoning, so each tells the model not to think. A prompt has to say the same.
CONVERSATION_REASONING_EFFORT: ReasoningEffortType = "off"
TINY_STORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"

_SHAPE_COLORS = {"red": (220, 40, 40), "green": (40, 170, 70), "blue": (50, 90, 220), "yellow": (240, 210, 40), "purple": (150, 60, 190), "orange": (240, 140, 30)}
_BACKGROUND_COLORS = {"black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128)}
_SHAPE_CORNERS = {"circle": 0, "triangle": 3, "square": 4}
_SHAPE_RADII = {"small": 0.18, "large": 0.36}  # as a share of the image side


class TextWindowDataset(Dataset[SampleType]):
    """One long token stream cut into windows of equal length, side by side. Every token is a target."""

    def __init__(self, token_stream: Tensor, window_length: int) -> None:
        self.token_stream = token_stream
        self.window_length = window_length

    def __len__(self) -> int:
        return len(self.token_stream) // self.window_length

    def __getitem__(self, index: int) -> SampleType:
        token_ids = self.token_stream[index * self.window_length : (index + 1) * self.window_length].long()
        return SampleType(token_ids=token_ids, is_target=torch.ones_like(token_ids, dtype=torch.bool), images=[])


class ImageCaptionDataset(Dataset[SampleType]):
    """Captioned images, listed one per line of a JSON Lines file as `{"image": path beside the file, "text": caption}`."""

    def __init__(self, captions_path: Path, encoder: SampleEncoder) -> None:
        self.directory = captions_path.parent
        self.encoder = encoder
        self.records: list[dict[str, str]] = [json.loads(line) for line in captions_path.read_text().splitlines()]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SampleType:
        record = self.records[index]
        return self.encoder.encode_document((self.directory / record["image"], record["text"]))


class ConversationDataset(Dataset[SampleType]):
    """Conversations, one per line of a JSON Lines file as `{"messages": [{"role": role, "content": [part, ...]}, ...]}`.

    A part is `{"text": text}` or `{"image": path beside the file}`. Only what the assistant says is a target.
    """

    def __init__(self, conversations_path: Path, encoder: SampleEncoder, token_limit: int) -> None:
        self.directory = conversations_path.parent
        self.encoder = encoder
        self.token_limit = token_limit  # a longer conversation is cut to this many tokens
        self.records: list[dict[str, list[dict]]] = [json.loads(line) for line in conversations_path.read_text().splitlines()]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SampleType:
        messages = [
            ChatMessageType(role=message["role"], content=tuple(self.directory / part["image"] if "image" in part else part["text"] for part in message["content"]))
            for message in self.records[index]["messages"]
        ]
        sample = self.encoder.encode_chat(messages, CONVERSATION_REASONING_EFFORT)
        return SampleType(token_ids=sample.token_ids[: self.token_limit], is_target=sample.is_target[: self.token_limit], images=sample.images)


def collate(samples: Sequence[SampleType], padding_token_id: int) -> BatchType:
    """Stacks samples into a batch, padding the shorter ones at the end. Padding is never a target."""
    return BatchType(
        token_ids=pad_sequence([sample.token_ids for sample in samples], batch_first=True, padding_value=padding_token_id),
        labels=pad_sequence([sample.token_ids.masked_fill(~sample.is_target, IGNORED_LABEL) for sample in samples], batch_first=True, padding_value=IGNORED_LABEL),
        images=[image for sample in samples for image in sample.images],
    )


def endless_batches(dataset: Dataset[SampleType], batch_size: int, padding_token_id: int, generator: torch.Generator) -> Iterator[BatchType]:
    """Shuffled batches without end: each pass over the dataset is in a new order.

    Raises:
        ValueError: The dataset cannot fill one batch.
    """
    # Every dataset here has a length, which torch's `Dataset` type leaves out.
    sample_count = len(cast(Sized, dataset))
    if sample_count < batch_size:
        raise ValueError(f"the dataset holds {sample_count} samples, a batch needs {batch_size}")
    loader = DataLoader(dataset, batch_size, shuffle=True, drop_last=True, collate_fn=partial(collate, padding_token_id=padding_token_id), generator=generator)
    return chain.from_iterable(repeat(loader))


def token_stream(documents: Sequence[str], tokenizer: Tokenizer) -> Tensor:
    """Joins documents into one token stream, an end-of-text token after each."""
    return torch.tensor([token_id for document_ids in tokenizer.encode_batch(documents) for token_id in (*document_ids, tokenizer.end_of_text_id)], dtype=torch.int32)


def _tiny_stories(megabytes: int, directory: Path) -> list[str]:
    text = download(TINY_STORIES_URL, directory / f"first-{megabytes}mb.txt", megabytes * 2**20).read_text(errors="ignore")
    # The download stops mid-story, so the last piece is dropped.
    return [story.strip() for story in text.split("<|endoftext|>")[:-1]]


def prepare_tiny_stories(tokenizer: Tokenizer, megabytes: int = 50, directory: Path = DATASETS_DIRECTORY / "tiny-stories") -> Tensor:
    """Downloads the start of the TinyStories corpus and tokenizes it, once.

    Args:
        tokenizer: Turns the stories into tokens.
        megabytes: How much of the 2.2 GB corpus to take.
        directory: Where the download and its tokens are kept.

    Returns:
        The stories as one token stream, see `TextWindowDataset`.
    """
    stream_path = directory / f"first-{megabytes}mb-tokens.pt"
    if not stream_path.exists():
        torch.save(token_stream(_tiny_stories(megabytes, directory), tokenizer), stream_path)
    return torch.load(stream_path, weights_only=True)


def _conversation_line(user_parts: list[dict[str, str]], reply: str) -> str:
    return json.dumps({"messages": [{"role": "user", "content": user_parts}, {"role": "assistant", "content": [{"text": reply}]}]}) + "\n"


def prepare_story_conversations(megabytes: int = 50, directory: Path = DATASETS_DIRECTORY / "tiny-stories") -> Path:
    """Turns each story of `prepare_tiny_stories` into a conversation, once: the user gives its first sentence to continue, the assistant replies with the rest.

    Args:
        megabytes: How much of the 2.2 GB corpus to take.
        directory: Where the download and the conversations are kept.

    Returns:
        The conversations file, see `ConversationDataset`.
    """
    conversations_path = directory / f"first-{megabytes}mb-conversations.jsonl"
    if not conversations_path.exists():
        # A sentence ends at a full stop, question or exclamation mark, where a capital or a quote follows. A story of one sentence has nothing to reply with.
        halves = (re.match(r"(.+?[.!?]\"?)\s+(?=[A-Z\"])(.+)", story, re.DOTALL) for story in _tiny_stories(megabytes, directory))
        conversations_path.write_text("".join(_conversation_line([{"text": f"Continue this story: {halved[1]}"}], halved[2]) for halved in halves if halved))
    return conversations_path


def prepare_shapes(image_count: int = 5000, image_side: int = 64, directory: Path = DATASETS_DIRECTORY / "shapes") -> Path:
    """Draws captioned images of single shapes, once. A caption can only be written by looking at its image.

    Args:
        image_count: How many images to draw.
        image_side: Their height and width in pixels.
        directory: Where the images and captions are kept.

    Returns:
        The captions file, see `ImageCaptionDataset`.
    """
    captions_path = directory / f"{image_count}-images-{image_side}px" / "captions.jsonl"
    if not captions_path.exists():
        (captions_path.parent / "images").mkdir(parents=True, exist_ok=True)
        generator = random.Random(0)
        records = []
        for index in range(image_count):
            size, color, shape, background = (generator.choice(list(choices)) for choices in (_SHAPE_RADII, _SHAPE_COLORS, _SHAPE_CORNERS, _BACKGROUND_COLORS))
            radius = _SHAPE_RADII[size] * image_side
            circle = (generator.uniform(radius, image_side - radius), generator.uniform(radius, image_side - radius), radius)
            image = Image.new("RGB", (image_side, image_side), _BACKGROUND_COLORS[background])
            if shape == "circle":
                ImageDraw.Draw(image).circle(circle[:2], radius, fill=_SHAPE_COLORS[color])
            else:
                ImageDraw.Draw(image).regular_polygon(circle, _SHAPE_CORNERS[shape], fill=_SHAPE_COLORS[color])
            image.save(captions_path.parent / "images" / f"{index:06d}.png")
            records.append({"image": f"images/{index:06d}.png", "text": f"a {size} {color} {shape} on a {background} background"})
        captions_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return captions_path


def prepare_shape_conversations(image_count: int = 5000, image_side: int = 64, directory: Path = DATASETS_DIRECTORY / "shapes") -> Path:
    """Turns each image of `prepare_shapes` into five questions about it, once.

    The answer changes with the question, so a reply takes reading the image and the question both.

    Returns:
        The conversations file, see `ConversationDataset`.
    """
    captions_path = prepare_shapes(image_count, image_side, directory)
    conversations_path = captions_path.with_name("conversations.jsonl")
    if not conversations_path.exists():
        lines = []
        for record in (json.loads(line) for line in captions_path.read_text().splitlines()):
            # A caption reads "a {size} {color} {shape} on a {background} background".
            _, size, color, shape, _, _, background, _ = record["text"].split()
            answers = {"What is in the image?": record["text"], "How big is the shape?": size, "What color is the shape?": color}
            answers |= {"What shape is it?": shape, "What color is the background?": background}
            lines += [_conversation_line([{"image": record["image"]}, {"text": question}], answer) for question, answer in answers.items()]
        conversations_path.write_text("".join(lines))
    return conversations_path
