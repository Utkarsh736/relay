from transformers import AutoTokenizer

class Tokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(
            cls,
            model_name: str,
            *,
            token: str | None = None
            ):

        hf_tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                token=token,
                )
        return cls(hf_tokenizer)

    def encode(self, text) -> str:
        return self._tokenizer(
                text,
                return_tensors="pt",
                )["input_ids"]

    def decode(self, token_ids) -> str:
        return self._tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                )

    @property
    def stop_token_ids(self) -> set[int]:
        ids = self._tokenizer.eos_token_id

        if ids is None:
            return set()

        if isinstance(ids, int):
            return {ids}

        return {int(token_id) for token_id in ids}
