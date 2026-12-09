from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class FakeModelOutput:
    logits: torch.Tensor


class FakeTokenizer:
    def __init__(self, *, eos_token_id: int | None = 99, vocab_size: int = 128) -> None:
        self._eos_token_id = eos_token_id
        self.vocab_size = vocab_size

    @property
    def eos_token_id(self) -> int | None:
        return self._eos_token_id

    @property
    def stop_token_ids(self) -> set[int]:
        return {self._eos_token_id} if self._eos_token_id is not None else set()

    def encode(self, text: str) -> torch.Tensor:
        tokens = text.split()
        ids = [((i + 1) % max(self.vocab_size - 2, 1)) + 1 for i in range(max(len(tokens), 1))]
        return torch.tensor([ids], dtype=torch.long)

    def decode(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        skip_special_tokens: bool = True,
    ) -> str:
        raw_ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        kept = [
            int(tid)
            for tid in raw_ids
            if not (
                skip_special_tokens
                and self._eos_token_id is not None
                and int(tid) == self._eos_token_id
            )
        ]
        return " ".join(f"t{tid}" for tid in kept)


class FakeCausalLM(torch.nn.Module):
    def __init__(self, scripted_tokens: Sequence[int], *, vocab_size: int = 128) -> None:
        super().__init__()
        self._scripted_tokens = list(scripted_tokens)
        self._vocab_size = vocab_size
        self._step = 0
        self.register_buffer("_anchor", torch.zeros(1))

    @property
    def device(self) -> torch.device:
        dev = self._anchor.device
        assert isinstance(dev, torch.device)
        return dev

    def forward(self, input_ids: torch.Tensor) -> FakeModelOutput:
        batch_size, seq_len = input_ids.shape
        logits = torch.full(
            (batch_size, seq_len, self._vocab_size),
            -10.0,
            dtype=torch.float32,
            device=input_ids.device,
        )
        next_id = (
            self._scripted_tokens[self._step]
            if self._step < len(self._scripted_tokens)
            else 1
        )
        logits[:, -1, next_id] = 10.0
        self._step += 1
        return FakeModelOutput(logits=logits)
