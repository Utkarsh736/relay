import torch


def run(
    prompt: str,
    model,
    tokenizer,
    *,
    max_new_tokens: int = 20,
    extra_stop_token_ids=(),
) -> str:

    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    input_ids = tokenizer.encode(prompt).to(model.device)

    if max_new_tokens <= 0:
        return tokenizer.decode(input_ids[0])

    stop_ids = set(tokenizer.stop_token_ids)
    stop_ids.update(extra_stop_token_ids)

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids)
            logits = outputs.logits

            next_token_logits = logits[:, -1, :]

            # Greedy choice
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            if next_token.item() in stop_ids:
                break

    return tokenizer.decode(input_ids[0])
