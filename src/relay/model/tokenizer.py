from collections.abc import Sequence
from typing import Any, Self

import torch
from transformers import AutoTokenizer


class Tokenizer:
    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, model_name: str, *, token: str | None = None) -> Self:
        hf_tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token,
        )
        return cls(hf_tokenizer)
    
    @property
    def pad_token_id(self) -> int:
        if self._tokenizer.pad_token_id is not None:
            return int(self._tokenizer.pad_token_id)
        stops = sorted(self.stop_token_ids)
        return stops[0] if stops else 0

    def encode_batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.encode(text).squeeze(0) for text in texts]
        max_len = max(r.numel() for r in rows)
        pad_id = self.pad_token_id

        ids_list, mask_list = [], []
        for r in rows:
            pad_len = max_len - r.numel()
            pads = torch.full((pad_len,), pad_id, dtype=r.dtype, device=r.device)
            zeros = torch.zeros(pad_len, dtype=torch.long, device=r.device)
            ones = torch.ones(r.numel(), dtype=torch.long, device=r.device)
            ids_list.append(torch.cat([pads, r]))
            mask_list.append(torch.cat([zeros, ones]))

        return torch.stack(ids_list), torch.stack(mask_list)

    def encode(self, text: str) -> torch.Tensor:
        input_ids = self._tokenizer(
            text,
            return_tensors="pt",
        )["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        return input_ids

    def decode(self, token_ids: Sequence[int] | torch.Tensor) -> str:
        ids: Any = (
            token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids
        )
        decoded = self._tokenizer.decode(
            ids,
            skip_special_tokens=True,
        )
        assert isinstance(decoded, str)
        return decoded

    @property
    def stop_token_ids(self) -> set[int]:
        ids = self._tokenizer.eos_token_id

        if ids is None:
            return set()

        if isinstance(ids, int):
            return {ids}

        return {int(token_id) for token_id in ids}
