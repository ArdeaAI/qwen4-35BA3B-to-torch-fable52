"""Qwen4 BPE tokenizer and chat encoding.

A conversation is laid out with control tokens: `<|im_start|>`, the role, the message, `<|im_end|>`.
Only that layout produces control tokens. Message text is read as plain characters, so nobody can forge a turn by typing one.
"""

import base64
import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import get_args

import tiktoken
import torch

from qwentorch.data.download import DATASETS_DIRECTORY, download
from qwentorch.data.image_processor import OFFICIAL_MAX_PIXELS, OFFICIAL_MIN_PIXELS, load_image
from qwentorch.types.batch import SampleType
from qwentorch.types.chat import ChatMessageType, ReasoningEffortType
from qwentorch.types.model_config import Qwen4VisionConfigType

OFFICIAL_REPOSITORY_URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main"
# Ids the official tokenizer sets aside for control tokens, after the learned vocabulary. Most have no use yet.
_CONTROL_TOKEN_SLOTS = 276

# A stretch of a sequence: its text or image file, whether control tokens are read in it, whether its tokens are targets.
type _SegmentType = tuple[str | Path, bool, bool]


class Tokenizer:
    """Qwen4's byte-pair encoding: text to token ids and back."""

    def __init__(self, directory: Path) -> None:
        settings = json.loads((directory / "tokenizer_config.json").read_text())
        # Each vocabulary line is a token's bytes in base64 and its id. Pairs with lower ids merge first.
        vocabulary_lines = (directory / "tiktoken.model").read_bytes().splitlines()
        merge_ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in vocabulary_lines if line)}
        names = {int(token_id): entry["content"] for token_id, entry in settings["added_tokens_decoder"].items()}
        control_tokens = {names.get(token_id, f"<|reserved_token_{token_id}|>"): token_id for token_id in range(len(merge_ranks), len(merge_ranks) + _CONTROL_TOKEN_SLOTS)}
        self._encoding = tiktoken.Encoding("qwen4", pat_str=settings["pretokenize_regex"], mergeable_ranks=merge_ranks, special_tokens=control_tokens)
        self.vocab_size = self._encoding.n_vocab
        self.end_of_text_id = control_tokens["<|endoftext|>"]
        self.end_of_turn_id = control_tokens["<|im_end|>"]

    def encode(self, text: str, allow_control_tokens: bool = False) -> list[int]:
        """Splits text into token ids. Unless allowed, the spelling of a control token is read as plain characters."""
        return self._encoding.encode(text, allowed_special="all") if allow_control_tokens else self._encoding.encode_ordinary(text)

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Encodes many plain texts at once, on several threads."""
        return self._encoding.encode_ordinary_batch(list(texts))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._encoding.decode(token_ids)

    def decode_stream(self, token_ids: Iterable[int]) -> Iterator[str]:
        """Decodes tokens as they arrive. A character's bytes can span tokens, so text is held back until its last character is whole."""
        held_back: list[int] = []
        for token_id in token_ids:
            held_back.append(token_id)
            text = self.decode(held_back)
            # No character is longer than four bytes: text still broken after four tokens is not waiting for anything.
            if not text.endswith("\ufffd") or len(held_back) >= 4:
                yield text
                held_back.clear()
        if held_back:
            yield self.decode(held_back)


def load_tokenizer(directory: Path = DATASETS_DIRECTORY / "tokenizer") -> Tokenizer:
    """Loads the tokenizer, downloading its two official files on first use."""
    for file_name in ("tiktoken.model", "tokenizer_config.json"):
        download(f"{OFFICIAL_REPOSITORY_URL}/{file_name}", directory / file_name)
    return Tokenizer(directory)


def _strip_outer_whitespace(parts: Sequence[str | Path]) -> list[str | Path]:
    """Trims a reply's leading and trailing whitespace, up to its first and last image."""
    parts = list(parts)
    for indices, strip in ((range(len(parts)), str.lstrip), (reversed(range(len(parts))), str.rstrip)):
        for index in indices:
            part = parts[index]
            if isinstance(part, Path):
                break
            parts[index] = strip(part)
            if parts[index]:
                break
    return parts


def _chat_segments(messages: Sequence[ChatMessageType], reasoning_effort: ReasoningEffortType, add_generation_prompt: bool) -> Iterator[_SegmentType]:
    """The official Qwen4 chat layout. Targets are what an assistant writes: its reasoning, its reply, and the token that ends its turn."""
    thinking_is_off = reasoning_effort == "off"
    # Every conversation opens with this instruction.
    effort_instruction = ChatMessageType(role="system", content=(f"Reasoning effort is set to {reasoning_effort}.",))
    for message in (effort_instruction, *messages):
        yield f"<|im_start|>{message.role}\n", True, False
        if message.role == "assistant":
            reasoning = message.reasoning.strip()
            yield "<think>", True, False
            yield reasoning, False, True
            # With thinking off, the empty think block is given to the model, not predicted by it.
            yield "</think>", True, bool(reasoning) or not thinking_is_off
            for part in _strip_outer_whitespace(message.content):
                yield part, False, True
            yield "<|im_end|>", True, True
            yield "\n", True, False
        else:
            for part in message.content:
                yield part, False, False
            yield "<|im_end|>\n", True, False
    if add_generation_prompt:
        yield "<|im_start|>assistant\n<think>" + ("</think>" if thinking_is_off else ""), True, False


class SampleEncoder:
    """Lays out text, images and conversations as the token sequences the model reads."""

    def __init__(
        self, tokenizer: Tokenizer, vision_config: Qwen4VisionConfigType, min_image_pixels: int = OFFICIAL_MIN_PIXELS, max_image_pixels: int = OFFICIAL_MAX_PIXELS
    ) -> None:
        self.tokenizer = tokenizer
        self.vision_config = vision_config
        self.min_image_pixels = min_image_pixels
        self.max_image_pixels = max_image_pixels

    def _encode(self, segments: Iterator[_SegmentType]) -> SampleType:
        token_side = self.vision_config.patch_size * self.vision_config.spatial_merge_size
        token_ids: list[int] = []
        is_target: list[bool] = []
        images = []
        for content, is_control, is_segment_target in segments:
            if isinstance(content, Path):
                image = load_image(content, self.vision_config, self.min_image_pixels, self.max_image_pixels)
                images.append(image)
                # One placeholder per image token. The model swaps the vision tower's output in at these positions.
                placeholders = "<|image_pad|>" * ((image.shape[1] // token_side) * (image.shape[2] // token_side))
                content, is_control, is_segment_target = f"<|vision_start|>{placeholders}<|vision_end|>", True, False
            segment_ids = self.tokenizer.encode(content, allow_control_tokens=is_control)
            token_ids += segment_ids
            is_target += [is_segment_target] * len(segment_ids)
        return SampleType(token_ids=torch.tensor(token_ids, dtype=torch.long), is_target=torch.tensor(is_target, dtype=torch.bool), images=images)

    def encode_document(self, parts: Sequence[str | Path]) -> SampleType:
        """Lays out raw text and images for pre-training, closed by the end-of-text token. All of the text is a target.

        Args:
            parts: Text, and images as file paths, in reading order.
        """
        return self._encode(iter([*((part, False, True) for part in parts), ("<|endoftext|>", True, True)]))

    def encode_prompt(self, parts: Sequence[str | Path]) -> SampleType:
        """Lays out raw text and images as a document left open, for the model to continue. Nothing is a target.

        Args:
            parts: Text, and images as file paths, in reading order.
        """
        return self._encode((part, False, False) for part in parts)

    def encode_chat(self, messages: Sequence[ChatMessageType], reasoning_effort: ReasoningEffortType = "high", add_generation_prompt: bool = False) -> SampleType:
        """Lays out a conversation in the official Qwen4 chat format.

        Args:
            messages: The conversation so far.
            reasoning_effort: How much the assistant should think before replying.
            add_generation_prompt: End with the opening of an assistant turn, for the model to continue.

        Raises:
            ValueError: The reasoning effort is not one the format knows.
        """
        if reasoning_effort not in get_args(ReasoningEffortType.__value__):
            raise ValueError(f"unsupported reasoning effort {reasoning_effort!r}")
        return self._encode(_chat_segments(messages, reasoning_effort, add_generation_prompt))
