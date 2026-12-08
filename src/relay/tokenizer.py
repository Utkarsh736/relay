import os

from dotenv import load_dotenv
from transformers import AutoTokenizer

load_dotenv()

def load_tokenizer():
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3-0.6B")
    hf_token = os.getenv("HF_TOKEN")

    return AutoTokenizer.from_pretrained(model_name, token=hf_token)
