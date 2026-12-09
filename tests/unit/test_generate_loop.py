import pytest

from relay.model.runner import run
from tests.unit.fakes import FakeCausalLM, FakeTokenizer


def test_stops_when_eos_encountered():
    tokenizer = FakeTokenizer(eos_token_id=99)
    model = FakeCausalLM([10, 20, 99, 30, 40])

    actual = run("hello", model, tokenizer, max_new_tokens=10)

    assert "t10" in actual
    assert "t20" in actual
    assert "t30" not in actual
    assert "t40" not in actual


def test_stops_at_max_new_tokens_without_eos():
    tokenizer = FakeTokenizer(eos_token_id=99)
    model = FakeCausalLM([3, 6, 9, 12, 15])

    actual = run("hello", model, tokenizer, max_new_tokens=3)

    assert "t3" in actual
    assert "t6" in actual
    assert "t9" in actual
    assert "t12" not in actual


def test_zero_max_new_tokens_runs_no_model_steps():
    tokenizer = FakeTokenizer(eos_token_id=99)
    model = FakeCausalLM([5, 6, 7])

    actual = run("hello", model, tokenizer, max_new_tokens=0)

    assert model._step == 0
    assert isinstance(actual, str)


@pytest.mark.parametrize("bad_limit", [-1, -10])
def test_negative_max_new_tokens_raises_value_error(bad_limit: int):
    tokenizer = FakeTokenizer(eos_token_id=99)
    model = FakeCausalLM([1, 2])

    with pytest.raises(ValueError):
        run("hello", model, tokenizer, max_new_tokens=bad_limit)


@pytest.mark.parametrize("bad_prompt", ["", "   "])
def test_empty_or_whitespace_prompt_raises_value_error(bad_prompt: str):
    tokenizer = FakeTokenizer(eos_token_id=99)
    model = FakeCausalLM([1, 2])

    with pytest.raises(ValueError):
        run(bad_prompt, model, tokenizer, max_new_tokens=5)
