"""Generation configuration types."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class GenerationConfigType:
    """How much to generate and how to pick each token. The sampling defaults are the official checkpoint's."""

    max_new_tokens: int = 200
    temperature: float = 1.0  # below 1 favors likely tokens, above 1 evens the odds; 0 always takes the likeliest
    top_k: int = 20  # only the this many likeliest tokens can be drawn
    top_p: float = 0.95  # of those, only the likeliest that together reach this probability

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.top_k < 1:
            raise ValueError("max_new_tokens and top_k must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be above 0 and at most 1")
