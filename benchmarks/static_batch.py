import json
import os
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

from relay.model.loader import load_model
from relay.model.runner import run_batch
from relay.model.tokenizer import Tokenizer


def benchmark_batch(
    prompts: list[str],
    model,
    tokenizer: Tokenizer,
    *,
    max_new_tokens: int = 30,
) -> dict:
    encoded_ids, _ = tokenizer.encode_batch(prompts)
    prompt_tokens_per_seq = [
        len(tokenizer.encode(p).squeeze(0)) for p in prompts
    ]

    t_start = time.perf_counter()
    outputs = run_batch(prompts, model, tokenizer, max_new_tokens=max_new_tokens)
    t_end = time.perf_counter()

    e2e_sec = max(t_end - t_start, 1e-9)
    total_generated_tokens = 0
    for prompt, out_text in zip(prompts, outputs):
        # Approximate or count generated tokens cleanly via tokenizer
        prompt_len = tokenizer.encode(prompt).shape[1]
        full_len = tokenizer.encode(out_text).shape[1]
        total_generated_tokens += max(full_len - prompt_len, 0)

    return {
        "phase": "static-batch",
        "batch_size": len(prompts),
        "prompt_tokens": prompt_tokens_per_seq,
        "padded_seq_len": int(encoded_ids.shape[1]),
        "total_generated_tokens": total_generated_tokens,
        "batch_e2e_ms": round(e2e_sec * 1000.0, 2),
        "batch_tokens_per_sec": round(total_generated_tokens / e2e_sec, 2),
    }


def main() -> None:
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    hf_token = os.getenv("HF_TOKEN")

    model = load_model(
        model_name, dtype=torch.float32, device_map="cpu", token=hf_token
    )
    tokenizer = Tokenizer.from_pretrained(model_name, token=hf_token)

    batch_prompts = [
        "Which country is Paris a capital of?",
        "Explain in two sentences why KV caching speeds up autoregressive decoding.",
        "Name three primary colors.",
    ]

    # Warmup
    run_batch(batch_prompts[:2], model, tokenizer, max_new_tokens=5)

    row = benchmark_batch(batch_prompts, model, tokenizer, max_new_tokens=30)
    row["model_name"] = model_name
    print(row)

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "static_batch.jsonl"
    with out_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
