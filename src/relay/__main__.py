import os

import torch
from dotenv import load_dotenv

from .model.loader import load_model
from .model.runner import run
from .model.tokenizer import Tokenizer


def main():
    load_dotenv()

    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    hf_token = os.getenv("HF_TOKEN")
    dtype_name = os.getenv("MODEL_DTYPE", "auto").lower()

    dtype_options = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_name not in dtype_options:
        raise ValueError(
            f"Unsupported MODEL_DTYPE={dtype_name!r}; "
            f"choose from {', '.join(dtype_options)}"
        )

    model = load_model(
        model_name,
        dtype=dtype_options[dtype_name],
        device_map="auto",
        token=hf_token,
    )
    tokenizer = Tokenizer.from_pretrained(model_name, token=hf_token)

    prompt = "Which country is Paris a capital of?"
    print(run(prompt, model, tokenizer, max_new_tokens=40))


if __name__ == "__main__":
    main()
