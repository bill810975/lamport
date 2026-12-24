"""Prepare local FP16 tensors in the serving environment. Never publish the weights."""

import hashlib
import shutil
from pathlib import Path

SOURCE = Path("Qwen3-0.6B-Base")
MODEL = "Qwen3-0.6B-Base-FP16"
WEIGHTS = "model.safetensors"
INPUTS = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "config.json": "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    WEIGHTS: "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def prepare():
    import torch
    from safetensors.torch import load_file, save_file

    for name, expected in INPUTS.items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"source file changed: {name}")
    source = load_file(SOURCE / WEIGHTS, device="cpu")
    if len(source) != 310 or any(w.dtype != torch.bfloat16 for w in source.values()):
        raise ValueError("unexpected tensor set")
    dest = Path(MODEL)
    dest.mkdir()
    for name in INPUTS:
        if name != WEIGHTS:
            shutil.copyfile(SOURCE / name, dest / name)
    # Keep the config and tokenizer byte identical. Both commands set --dtype float16.
    converted = {k: source[k].half() for k in sorted(source)}
    if any(not torch.isfinite(t).all() for t in converted.values()):
        raise ValueError("nonfinite FP16 weight")
    save_file(converted, dest / WEIGHTS, metadata={"format": "pt"})
    check = load_file(dest / WEIGHTS, device="cpu")
    if check.keys() != source.keys() or any(
        w.dtype != torch.float16 or not torch.equal(w, source[k].half()) for k, w in check.items()
    ):
        raise ValueError("FP16 round trip failed")
    print(len(check), "FP16 tensors", digest(dest / WEIGHTS))


if __name__ == "__main__":
    prepare()
