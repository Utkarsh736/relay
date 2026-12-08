import torch

from transformers import AutoModelForCausalLM

def load_model(
        model_name: str,
        *,
        dtype="auto",
        device_map="auto",
        token: str | None = None,
        ):

    model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map,
            token=token,
            )


    model.eval()
    return model


