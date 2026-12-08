import os
import torch

from dotenv import load_dotenv
from transformers import AutoModelForCausalLM

load_dotenv()

DTYPES = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        }

def load_model():
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    hf_token = os.getenv("HF_TOKEN")
    dtype_name = os.getenv("MODEL_DTYPE", "auto").lower()

    if dtype_name not in DTYPES:
        raise ValueError(
                f"Unsupported MODEL_DTYPE={dtype_name!r};"
                f"choose from {', '.join(DTYPES)}"
                )
    model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=hf_token,
            device_map="auto",
            dtype=DTYPES[dtype_name],
            )

    model.eval()
    return model


