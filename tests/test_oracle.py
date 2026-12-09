from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import load_oracle_text_config


def test_our_defaults_match_the_reference(config: Qwen4ConfigType) -> None:
    theirs = load_oracle_text_config("tiny")
    assert (config.text_config.seed, config.text_config.norm_topk_prob) == (theirs.seed, theirs.norm_topk_prob)
