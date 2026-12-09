import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from relay.engine import run


@pytest.mark.slow
def test_greedy_matches_hf_generate():
    model_name = "Qwen/Qwen3-0.6B"
    prompt = "Which country is Paris a capital of?"
    max_new_tokens = 15

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    assert tokenizer is not None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        device_map="cpu",
    )
    model.eval()

    actual_text = run(prompt, model, tokenizer, max_new_tokens=max_new_tokens)

    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    new_token_ids = generated_ids[0][prompt_len:]
    expected_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    assert isinstance(expected_text, str)

    assert expected_text in actual_text or actual_text == expected_text
