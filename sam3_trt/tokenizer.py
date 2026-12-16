"""Shared CLIP prompt encoding without model or GPU dependencies."""

from functools import lru_cache

from tokenizers import Tokenizer


def load_tokenizer(path):
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as error:
        # The Rust bindings report file and JSON errors as plain exceptions.
        raise OSError(f"Cannot load tokenizer {path}: {error}") from error
    eos = "<|endoftext|>"
    pad_id = tokenizer.token_to_id(eos)
    if pad_id is None or tokenizer.token_to_id("<|startoftext|>") is None:
        raise ValueError("Expected the SAM 3 CLIP tokenizer")
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=32, pad_id=pad_id, pad_token=eos)

    @lru_cache(maxsize=64)
    def encode(text):
        tokens = tokenizer.encode(text)
        if len(tokens.ids) != 32 or sum(tokens.attention_mask) <= 2:
            raise ValueError("Expected 1 to 30 text tokens")
        return tokens.ids, tokens.attention_mask

    return encode
