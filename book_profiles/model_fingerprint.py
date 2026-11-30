"""Identify the local encoder and tokenizer files used for inference."""

import hashlib
from pathlib import Path


def encoder_fingerprint(directory):
    root = Path(directory)
    names = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.txt",
        "vocab.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "spiece.model",
        "pytorch_model.bin",
    }
    files = sorted(
        (
            p
            for p in root.iterdir()
            if p.is_file()
            and (
                p.name in names
                or p.suffix == ".safetensors"
                or p.name.endswith(".index.json")
                or p.name.startswith("pytorch_model-")
            )
        )
    )
    if not any((p.suffix == ".safetensors" or p.name.startswith("pytorch_model") for p in files)):
        raise ValueError("Encoder directory contains no model weights")
    result = {}
    for path in files:
        with path.open("rb") as stream:
            result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result
