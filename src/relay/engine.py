import torch

def run(prompt: str, model, tokenizer, max_new_tokens: int = 20) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids)
            logits = outputs.logits

            next_token_logits = logits[:, -1, :]
            
            # Greedy choice
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            if (
                tokenizer.eos_token_id is not None
                and next_token.item() == tokenizer.eos_token_id
                ):

                break

    return tokenizer.decode(input_ids[0], skip_special_token=True)


