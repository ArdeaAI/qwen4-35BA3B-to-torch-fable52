import torch
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_oracle_config, load_oracle_text_config


def test_our_defaults_match_the_reference() -> None:
    ours = Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "tiny.json").read_text()).text_config
    theirs = load_oracle_text_config("tiny")
    assert (ours.seed, ours.norm_topk_prob) == (theirs.seed, theirs.norm_topk_prob)


def test_reference_runs_the_tiny_config() -> None:
    model = Qwen4MoeForConditionalGeneration(load_oracle_config("tiny")).eval()
    # Longer than `indexer_budget`, so sparse attention has to select.
    input_ids = torch.randint(0, 1000, (1, 96))
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    assert logits.shape == (1, 96, 248320)
