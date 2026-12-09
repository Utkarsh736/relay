from collections.abc import Sequence
from typing import Any, Self

import torch
from transformers import AutoTokenizer


class Tokenizer:
    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls, model_name: str, *, token: str | None = None
    ) -> Self:
        hf_tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token,
        )
        return cls(hf_tokenizer)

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
