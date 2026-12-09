"""Chat conversation types."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

type ChatRoleType = Literal["system", "user", "assistant"]
type ReasoningEffortType = Literal["xhigh", "high", "low", "off"]


@dataclass(frozen=True, kw_only=True)
class ChatMessageType:
    role: ChatRoleType
    content: tuple[str | Path, ...]  # text, and images as file paths, in reading order
    reasoning: str = ""  # an assistant's thinking, kept apart from its reply

    def __post_init__(self) -> None:
        if self.role not in get_args(ChatRoleType.__value__):
            raise ValueError(f"unsupported role {self.role!r}")
        if self.reasoning and self.role != "assistant":
            raise ValueError("only an assistant message carries reasoning")
