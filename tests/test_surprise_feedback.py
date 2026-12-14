import json
import math
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.testing import assert_close

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.surprise_feedback import SurpriseFeedback
from qwentorch.training.loop import train
from qwentorch.types.batch import BatchType
from qwentorch.types.model_config import Qwen4ConfigType, Qwen4TextConfigType, SurpriseFeedbackConfigType, SurpriseSignalType
from qwentorch.types.training_config import TrainingConfigType

PROJECT_ROOT = Path(__file__).parent.parent
SMALL_VOCABULARY = 50


def with_feedback(config_json: str, signal: str, layer_id: int = 3) -> Qwen4ConfigType:
    """A model with surprise feedback. By default it enters the micro model's third layer: two layers below the readout, a DeltaNet and a sparse attention above."""
    raw = json.loads(config_json)
    raw["text_config"]["surprise_feedback"] = {"layer_id": layer_id, "signal": signal}
    return Qwen4ConfigType.from_json(json.dumps(raw))


def feedback_of(model: ConditionalGenerationModel) -> SurpriseFeedback:
    feedback = model.model.language_model.surprise_feedback
    assert feedback is not None
    return feedback


def make_live(feedback: SurpriseFeedback) -> SurpriseFeedback:
    """The injection starts at zero, where the feedback changes nothing. Random weights make it count."""
    with torch.no_grad():
        feedback.inject_weight.normal_(std=0.05)
        feedback.surprisal_weight.normal_(std=0.05)
    return feedback


def random_inputs(text_config: Qwen4TextConfigType, sequence: int) -> tuple[Tensor, Tensor, Tensor]:
    """Streams, token ids and an output embedding over a small vocabulary."""
    streams = torch.randn(2, sequence, text_config.hc_count * text_config.hidden_size)
    return streams, torch.randint(0, SMALL_VOCABULARY, (2, sequence)), torch.randn(SMALL_VOCABULARY, text_config.hidden_size)


def one_batch(micro_config: Qwen4ConfigType) -> BatchType:
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (2, 48))
    return BatchType(token_ids=token_ids, labels=token_ids, images=[])


@pytest.mark.parametrize("config_name", ["qwen4-35b-a3b", "tiny"])
def test_the_shipped_configs_have_no_surprise_feedback(config_name: str) -> None:
    assert Qwen4ConfigType.from_json((PROJECT_ROOT / "configs" / f"{config_name}.json").read_text()).text_config.surprise_feedback is None


def test_without_feedback_the_model_has_no_such_tensors_and_no_readout(micro_config: Qwen4ConfigType) -> None:
    model = ConditionalGenerationModel(micro_config).eval()
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (2, 20))

    with torch.no_grad():
        logits, router_logits, _, draft_logits = model.forward_with_drafts(token_ids, (), draft_step_count=1)
        with_readout = model.forward_with_readout(token_ids, (), draft_step_count=1)

    assert model.model.language_model.surprise_feedback is None
    assert not any("surprise_feedback" in name for name in model.state_dict())
    assert with_readout[4] is None
    for from_readout_pass, from_drafts_pass in ((with_readout[0], logits), (with_readout[1], router_logits), (with_readout[3][0], draft_logits[0])):
        assert_close(from_readout_pass, from_drafts_pass)


@pytest.mark.parametrize("signal", ["error", "label"])
def test_a_model_with_feedback_starts_with_the_same_weights_and_the_same_function(micro_config: Qwen4ConfigType, micro_config_json: str, signal: str) -> None:
    torch.manual_seed(7)
    without = ConditionalGenerationModel(micro_config).eval()
    torch.manual_seed(7)
    with_it = ConditionalGenerationModel(with_feedback(micro_config_json, signal)).eval()
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (2, 20))

    tensors, tensors_with_it = without.state_dict(), with_it.state_dict()

    # The module draws no random numbers, so every weight the two models share is the same draw.
    assert all(torch.equal(tensor, tensors_with_it[name]) for name, tensor in tensors.items())
    assert all(name.startswith("model.language_model.surprise_feedback.") for name in tensors_with_it.keys() - tensors.keys())
    assert sum(tensors_with_it[name].numel() for name in tensors_with_it.keys() - tensors.keys()) == 8 * 64 * 64 + 8 * 64
    with torch.no_grad():
        assert_close(with_it(token_ids)[0], without(token_ids)[0])


def test_the_error_is_the_readouts_log_likelihood_gradient_shrunk_by_the_tokens_probability(micro_config: Qwen4ConfigType) -> None:
    text_config = micro_config.text_config
    hidden = text_config.hidden_size
    feedback = SurpriseFeedback(text_config, SurpriseFeedbackConfigType(layer_id=3, signal="error"))
    # The first stream takes the signal as it is, and the second stream's first dimension the surprisal.
    with torch.no_grad():
        feedback.inject_weight[:hidden] = torch.eye(hidden)
        feedback.surprisal_weight[hidden] = 1.0
    streams, token_ids, output_embedding = random_inputs(text_config, sequence=6)

    with torch.no_grad():
        addition, readout_logits = feedback(streams, token_ids, output_embedding)

    # The same gradient, taken by autograd.
    readout = F.linear(feedback.readout_norm(streams), feedback.readout_weight)[:, :-1].detach().requires_grad_()
    log_probability = F.linear(readout, output_embedding).log_softmax(-1).gather(-1, token_ids[:, 1:, None])
    (gradient,) = torch.autograd.grad(log_probability.sum(), readout)
    unit_gradient = gradient * torch.rsqrt(gradient.pow(2).mean(-1, keepdim=True) + text_config.rms_norm_eps)
    assert_close(addition[:, 1:, :hidden], (unit_gradient * (1 - log_probability.exp())).detach(), rtol=1e-4, atol=1e-5)
    assert_close(addition[:, 1:, hidden], -log_probability.detach().squeeze(-1) / math.log(SMALL_VOCABULARY), rtol=1e-4, atol=1e-5)
    # Nothing predicted a sequence's first token, and no other dimension was wired.
    assert not addition[:, 0].any() and not addition[:, :, hidden + 1 :].any()
    assert_close(readout_logits, F.linear(readout, output_embedding).detach())


def test_an_expected_token_sends_next_to_nothing_and_an_unexpected_one_a_full_signal(micro_config: Qwen4ConfigType) -> None:
    text_config = micro_config.text_config
    hidden = text_config.hidden_size
    feedback = SurpriseFeedback(text_config, SurpriseFeedbackConfigType(layer_id=3, signal="error"))
    with torch.no_grad():
        feedback.inject_weight[:hidden] = torch.eye(hidden)
    streams, _, output_embedding = random_inputs(text_config, sequence=2)
    # An output embedding this large makes the readout certain of one token at each position.
    output_embedding = 1000 * output_embedding
    expected_token = F.linear(F.linear(feedback.readout_norm(streams), feedback.readout_weight), output_embedding)[:, 0].argmax(-1)

    def signal_size(second_token: Tensor) -> Tensor:
        """The root mean square of what the second token's position is sent."""
        with torch.no_grad():
            addition, _ = feedback(streams, torch.stack((expected_token, second_token), dim=1), output_embedding)
        return addition[:, 1, :hidden].pow(2).mean(-1).sqrt()

    assert (signal_size(expected_token) < 1e-3).all()
    assert_close(signal_size((expected_token + 1) % SMALL_VOCABULARY), torch.ones(2), rtol=1e-3, atol=1e-3)


def test_the_label_signal_is_the_arriving_tokens_output_embedding_whatever_was_predicted(micro_config: Qwen4ConfigType) -> None:
    text_config = micro_config.text_config
    hidden = text_config.hidden_size
    feedback = SurpriseFeedback(text_config, SurpriseFeedbackConfigType(layer_id=3, signal="label"))
    with torch.no_grad():
        feedback.inject_weight[:hidden] = torch.eye(hidden)
        feedback.surprisal_weight[hidden] = 1.0
    streams, token_ids, output_embedding = random_inputs(text_config, sequence=6)

    with torch.no_grad():
        addition, _ = feedback(streams, token_ids, output_embedding)
        addition_from_other_streams, _ = feedback(torch.randn_like(streams), token_ids, output_embedding)

    arrived = output_embedding[token_ids[:, 1:]]
    assert_close(addition[:, 1:, :hidden], arrived * torch.rsqrt(arrived.pow(2).mean(-1, keepdim=True) + text_config.rms_norm_eps))
    assert torch.equal(addition, addition_from_other_streams)
    assert not addition[:, :, hidden:].any()


@pytest.mark.parametrize("signal", ["error", "label"])
def test_feedback_about_a_token_lands_on_that_token_and_comes_from_the_position_before(micro_config: Qwen4ConfigType, signal: SurpriseSignalType) -> None:
    text_config = micro_config.text_config
    feedback = make_live(SurpriseFeedback(text_config, SurpriseFeedbackConfigType(layer_id=3, signal=signal)))
    streams, token_ids, output_embedding = random_inputs(text_config, sequence=10)
    other_token_ids, other_streams = token_ids.clone(), streams.clone()
    other_token_ids[:, 6] = (token_ids[:, 6] + 1) % SMALL_VOCABULARY
    other_streams[:, 6] += 1.0

    with torch.no_grad():
        addition, _ = feedback(streams, token_ids, output_embedding)
        after_token_change, _ = feedback(streams, other_token_ids, output_embedding)
        after_streams_change, _ = feedback(other_streams, token_ids, output_embedding)

    def changed_positions(other: Tensor) -> list[int]:
        return ((other - addition).abs().amax(dim=(0, 2)) > 1e-6).nonzero().flatten().tolist()

    # One position earlier and the model would be told a token before reading it.
    assert changed_positions(after_token_change) == [6]
    # The prediction made at position 6 is judged at position 7. The label signal carries no prediction at all.
    assert changed_positions(after_streams_change) == ([7] if signal == "error" else [])


def test_withholding_the_feedback_zeroes_the_addition_and_keeps_the_readout(micro_config: Qwen4ConfigType) -> None:
    feedback = make_live(SurpriseFeedback(micro_config.text_config, SurpriseFeedbackConfigType(layer_id=3, signal="error")))
    inputs = random_inputs(micro_config.text_config, sequence=6)

    with torch.no_grad():
        addition, readout_logits = feedback(*inputs)
        feedback.is_silenced = True
        withheld_addition, withheld_readout_logits = feedback(*inputs)

    assert addition[:, 1:].any() and not withheld_addition.any()
    assert withheld_addition.shape == addition.shape and torch.equal(withheld_readout_logits, readout_logits)


@pytest.mark.parametrize("signal", ["error", "label"])
def test_fed_in_pieces_the_module_equals_the_whole_sequence(micro_config: Qwen4ConfigType, signal: SurpriseSignalType) -> None:
    feedback = make_live(SurpriseFeedback(micro_config.text_config, SurpriseFeedbackConfigType(layer_id=3, signal=signal)))
    streams, token_ids, output_embedding = random_inputs(micro_config.text_config, sequence=12)
    state = feedback.initial_state(batch_size=2)

    with torch.no_grad():
        addition, readout_logits = feedback(streams, token_ids, output_embedding)
        pieces = [
            feedback(piece, piece_token_ids, output_embedding, state) for piece, piece_token_ids in zip(streams.split([5, 1, 1, 5], dim=1), token_ids.split([5, 1, 1, 5], dim=1))
        ]

    assert_close(torch.cat([piece_addition for piece_addition, _ in pieces], dim=1), addition, rtol=1e-4, atol=1e-5)
    # The first piece scores four tokens. Every later one also scores its first, which the piece before predicted.
    assert [piece_logits.shape[1] for _, piece_logits in pieces] == [4, 1, 1, 5]
    assert_close(torch.cat([piece_logits for _, piece_logits in pieces], dim=1), readout_logits, rtol=1e-4, atol=1e-5)


def test_cached_logits_equal_uncached_with_feedback(token_ids: Tensor, cuts: list[int]) -> None:
    """The model size and the pieces of `test_conditional_generation`'s cached test, with feedback entering the fifth of the eight layers, as in the experiment."""
    model = ConditionalGenerationModel(with_feedback((PROJECT_ROOT / "configs" / "tiny.json").read_text(), "error", layer_id=5)).eval()
    make_live(feedback_of(model))
    cache = model.initial_cache(batch_size=2)

    with torch.no_grad():
        whole_logits, *_ = model(token_ids)
        pieces = [model(piece, (), cache)[0] for piece in token_ids.split(cuts, dim=1)]

    assert_close(torch.cat(pieces, dim=1), whole_logits, rtol=1e-4, atol=1e-5)


def test_the_model_reads_no_token_early_through_the_feedback(micro_config_json: str) -> None:
    config = with_feedback(micro_config_json, "error")
    model = ConditionalGenerationModel(config).eval()
    make_live(feedback_of(model))
    token_ids = torch.randint(0, config.text_config.vocab_size, (1, 40))
    changed_token_ids = token_ids.clone()
    changed_token_ids[0, 30] = (token_ids[0, 30] + 1) % config.text_config.vocab_size

    with torch.no_grad():
        logits, changed_logits = model(token_ids)[0], model(changed_token_ids)[0]
        feedback_of(model).is_silenced = True
        silenced_logits = model(token_ids)[0]

    assert int(((logits - changed_logits).abs().amax(-1)[0] > 1e-6).nonzero()[0]) == 30
    # And the feedback does reach the logits: without it they differ from the second position on.
    assert int(((logits - silenced_logits).abs().amax(-1)[0] > 1e-6).nonzero()[0]) == 1


def test_the_readout_reports_one_prediction_per_token_that_follows_another(micro_config_json: str) -> None:
    config = with_feedback(micro_config_json, "error")
    model = ConditionalGenerationModel(config).eval()
    token_ids = torch.randint(0, config.text_config.vocab_size, (2, 20))

    with torch.no_grad():
        logits, _, _, _, readout_logits = model.forward_with_readout(token_ids, (), draft_step_count=0)

    assert readout_logits is not None and readout_logits.shape == (2, 19, config.text_config.vocab_size)
    assert logits.shape == (2, 20, config.text_config.vocab_size)


@pytest.mark.parametrize(
    "broken", [{"layer_id": 1, "signal": "error"}, {"layer_id": 5, "signal": "error"}, {"layer_id": 3, "signal": "noise"}, {"layer_id": 3, "signal": "error", "gain": 2}]
)
def test_an_invalid_feedback_setting_is_rejected(micro_config_json: str, broken: dict[str, object]) -> None:
    raw = json.loads(micro_config_json)
    raw["text_config"]["surprise_feedback"] = broken

    with pytest.raises(ValueError):
        Qwen4ConfigType.from_json(json.dumps(raw))


def test_the_drafting_heads_layers_take_no_feedback(micro_config_json: str) -> None:
    text_config = with_feedback(micro_config_json, "error").text_config

    assert text_config.surprise_feedback == SurpriseFeedbackConfigType(layer_id=3, signal="error")
    assert text_config.for_multi_token_prediction().surprise_feedback is None
    assert replace(text_config, surprise_feedback=None) == Qwen4ConfigType.from_json(micro_config_json).text_config


@pytest.mark.parametrize("signal", ["error", "label"])
def test_training_teaches_the_readout_and_opens_the_injection(micro_config: Qwen4ConfigType, micro_config_json: str, signal: str) -> None:
    config = with_feedback(micro_config_json, signal)
    model, batch = ConditionalGenerationModel(config), one_batch(micro_config)
    training_config = TrainingConfigType(step_count=12, warmup_step_count=2, learning_rate=1e-2, draft_step_count=0)

    steps = list(train(model, config.text_config, repeat(batch), [batch], training_config, torch.device("cpu")))
    readout_losses = [readout_loss for step in steps if (readout_loss := step.readout_loss) is not None]

    assert len(readout_losses) == 12 and readout_losses[-1] < readout_losses[0]
    assert steps[-1].next_token_loss < steps[0].next_token_loss
    assert feedback_of(model).inject_weight.any()
    # The error arm alone sends a surprisal.
    assert bool(feedback_of(model).surprisal_weight.any()) == (signal == "error")


def test_a_model_without_feedback_records_no_readout_loss(micro_config: Qwen4ConfigType) -> None:
    model, batch = ConditionalGenerationModel(micro_config), one_batch(micro_config)
    training_config = TrainingConfigType(step_count=2, warmup_step_count=1, draft_step_count=0)

    steps = list(train(model, micro_config.text_config, repeat(batch), [batch], training_config, torch.device("cpu")))

    assert [step.readout_loss for step in steps] == [None, None]


def test_with_its_feedback_withheld_a_model_trains_as_one_built_without_it(micro_config: Qwen4ConfigType, micro_config_json: str) -> None:
    """The readout's loss reaches the readout alone, and its gradient is clipped apart: the only way the module changes training is through what it injects."""
    torch.manual_seed(7)
    without = ConditionalGenerationModel(micro_config)
    torch.manual_seed(7)
    with_it = ConditionalGenerationModel(with_feedback(micro_config_json, "error"))
    feedback_of(with_it).is_silenced = True
    batch = one_batch(micro_config)
    # Clipped hard, so a readout gradient counted into the model's norm would show.
    training_config = TrainingConfigType(step_count=3, warmup_step_count=1, learning_rate=1e-2, gradient_clip_norm=0.1, draft_step_count=0)

    torch.manual_seed(11)
    steps_without = list(train(without, micro_config.text_config, repeat(batch), [batch], training_config, torch.device("cpu")))
    torch.manual_seed(11)
    steps_with_it = list(train(with_it, with_feedback(micro_config_json, "error").text_config, repeat(batch), [batch], training_config, torch.device("cpu")))

    trained_with_it = with_it.state_dict()
    for name, tensor in without.state_dict().items():
        if tensor.is_floating_point():
            assert_close(trained_with_it[name], tensor, rtol=1e-5, atol=1e-7, msg=name)
        else:
            assert torch.equal(trained_with_it[name], tensor), name
    assert [step.next_token_loss for step in steps_with_it] == pytest.approx([step.next_token_loss for step in steps_without], rel=1e-5)
    # The readout itself did train.
    assert not torch.equal(feedback_of(with_it).readout_weight, torch.eye(64).repeat(1, 4) / 4)
    assert not feedback_of(with_it).inject_weight.any()
