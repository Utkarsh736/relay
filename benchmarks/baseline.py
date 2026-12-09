import json
import os
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

from relay.model.loader import load_model
from relay.model.tokenizer import Tokenizer


def generate_with_metrics(
    prompt: str,
    model,
    tokenizer: Tokenizer,
    *,
    max_new_tokens: int = 30,
    stop_token_ids: set[int] | None = None,
) -> dict:
    stop_ids = set(tokenizer.stop_token_ids)
    if stop_token_ids:
        stop_ids.update(stop_token_ids)

    input_ids = tokenizer.encode(prompt).to(model.device)
    prompt_tokens = input_ids.shape[1]
    generated_tokens = 0

    t_start = time.perf_counter()
    first_token_time: float | None = None

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids)
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            generated_tokens += 1

            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now

            if next_token.item() in stop_ids:
                break

    t_end = time.perf_counter()
    e2e_sec = max(t_end - t_start, 1e-9)
    ttft_sec = (first_token_time - t_start) if first_token_time is not None else e2e_sec
    decode_sec = max(t_end - first_token_time, 0.0) if first_token_time is not None else 0.0
    tpot_ms = (
        (decode_sec / (generated_tokens - 1)) * 1000.0
        if generated_tokens > 1
        else 0.0
    )

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "ttft_ms": round(ttft_sec * 1000.0, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round(e2e_sec * 1000.0, 2),
        "tokens_per_sec": round(generated_tokens / e2e_sec, 2),
    }


def main() -> None:
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    hf_token = os.getenv("HF_TOKEN")

    model = load_model(model_name, dtype=torch.float32, device_map="cpu", token=hf_token)
    tokenizer = Tokenizer.from_pretrained(model_name, token=hf_token)

    prompts = [
        "Which country is Paris a capital of?",
        "Explain in two sentences why KV caching speeds up autoregressive decoding.",
    ]

    # Warmup
    generate_with_metrics(prompts[0], model, tokenizer, max_new_tokens=5)

    results = []
    for prompt in prompts:
        metrics = generate_with_metrics(prompt, model, tokenizer, max_new_tokens=30)
        metrics["model_name"] = model_name
        results.append(metrics)
        print(metrics)

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "baseline_single.jsonl"
    with out_file.open("a", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
