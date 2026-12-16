"""Check text prompts without loading a plan or model weights."""

import os
from pathlib import Path
import subprocess

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from sam3_trt.tokenizer import load_tokenizer


PROMPTS = [
    "cat", "silver metal bracket", "M6 screw, blue!", "螺丝", "  CAFÉ  ",
    "cafe\u0301", "a\tblue car", "😸", "a <|endoftext|> b", "cat " * 30, "cat",
]


def test_prompt_switching_and_token_limit(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"<|startoftext|>": 0, "<|endoftext|>": 1, "cat": 2, "dog": 3}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|startoftext|> $A <|endoftext|>",
        special_tokens=[("<|startoftext|>", 0), ("<|endoftext|>", 1)],
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    encode = load_tokenizer(path)
    assert encode("cat") == ([0, 2] + [1] * 30, [1] * 3 + [0] * 29)
    assert encode("dog")[0][1] == 3
    assert encode("cat")[0][1] == 2
    assert sum(encode("cat " * 30)[1]) == 32
    for invalid in ("   ", "cat " * 31):
        with pytest.raises(ValueError):
            encode(invalid)


@pytest.fixture(scope="module")
def tokenizer_path():
    if "SAM3_TOKENIZER" not in os.environ:
        pytest.skip("Set SAM3_TOKENIZER to an exported tokenizer.json")
    return Path(os.environ["SAM3_TOKENIZER"])


def test_hugging_face_tokenizer_parity(tokenizer_path):
    # Sam3Processor uses this tokenizer with max_length=32 and max-length padding.
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/sam3", local_files_only=True)
    encode = load_tokenizer(tokenizer_path)
    for text in PROMPTS:
        expected = tokenizer(text, padding="max_length", max_length=32)
        assert encode(text) == (expected.input_ids, expected.attention_mask), text


@pytest.mark.skipif("SAM3_CPP_TOKENIZER" not in os.environ, reason="needs the C++ test_tokenizer executable")
def test_cpp_tokenizer_parity(tokenizer_path):
    encode = load_tokenizer(tokenizer_path)
    result = subprocess.run(
        [os.environ["SAM3_CPP_TOKENIZER"], tokenizer_path],
        input="\n".join([*PROMPTS, "cat " * 31, "  "]) + "\n",
        text=True, capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    assert lines[-2:] == ["invalid", "invalid"]
    assert [list(map(int, line.split())) for line in lines[:-2]] == [
        row for text in PROMPTS for row in encode(text)
    ]
