from collections.abc import Iterable, Sequence

import torch


def run_batch(
    prompts: Sequence[str],
    model,
    tokenizer,
    *,
    max_new_tokens: int = 20,
    extra_stop_token_ids: Iterable[int] = (),
) -> list[str]:
    if not prompts:
        raise ValueError("prompts must be a non-empty sequence")
    for prompt in prompts:
        if not prompt or not prompt.strip():
            raise ValueError("each prompt must be a non-empty string")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    input_ids, attention_mask = tokenizer.encode_batch(prompts)
    input_ids = input_ids.to(model.device)
    attention_mask = attention_mask.to(model.device)

    batch_size, prompt_len = input_ids.shape
    pad_id = tokenizer.pad_token_id

    if max_new_tokens == 0:
        return [tokenizer.decode(row) for row in input_ids]

    stop_ids = set(tokenizer.stop_token_ids)
    stop_ids.update(extra_stop_token_ids)

    finished = [False] * batch_size
    generated_tokens: list[list[int]] = [[] for _ in range(batch_size)]

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if all(finished):
                break

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            next_token_logits = outputs.logits[:, -1, :]
            next_tokens = torch.argmax(next_token_logits, dim=-1)

            step_tokens: list[int] = []
            step_mask: list[int] = []

            for i in range(batch_size):
                if finished[i]:
                    step_tokens.append(pad_id)
                    step_mask.append(0)
                    continue

                tok_id = int(next_tokens[i].item())
                if tok_id in stop_ids:
                    finished[i] = True
                    step_tokens.append(pad_id)
                    step_mask.append(0)
                else:
                    generated_tokens[i].append(tok_id)
                    step_tokens.append(tok_id)
                    step_mask.append(1)

            next_col = torch.tensor(
                step_tokens, dtype=input_ids.dtype, device=input_ids.device
            ).unsqueeze(1)
            next_mask = torch.tensor(
                step_mask, dtype=attention_mask.dtype, device=attention_mask.device
            ).unsqueeze(1)

            input_ids = torch.cat([input_ids, next_col], dim=1)
            attention_mask = torch.cat([attention_mask, next_mask], dim=1)

    outputs_list: list[str] = []
    for i in range(batch_size):
        row_ids = input_ids[i, :prompt_len].tolist() + generated_tokens[i]
        outputs_list.append(tokenizer.decode(row_ids))
    return outputs_list


def run(
    prompt: str,
    model,
    tokenizer,
    *,
    max_new_tokens: int = 20,
    extra_stop_token_ids: Iterable[int] = (),
) -> str:
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return run_batch(
        [prompt],
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        extra_stop_token_ids=extra_stop_token_ids,
    )[0]
