"""Download the pinned public checkpoint once. Inference never calls this module."""
import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
# Git object IDs for ordinary files; SHA-256 for the LFS weight payload.
FILES = {
    "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
    "config.json": "0dbb161213629a23f0fc00ef286e6b1e366d180f",
    "generation_config.json": "dfc11073787daf1b0f9c0f1499487ab5f4c93738",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}

MODELS = {
    "qwen2.5-0.5b-instruct": (REPO, REVISION, FILES),
    "qwen2.5-1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", {
        **FILES, "config.json": "f81ead14ab072d65a07817f83a3ee0e5a1890d10",
        "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    }),
    "qwen2.5-3b-instruct": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", {
        **{name: FILES[name] for name in ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")},
        "LICENSE": "ed317377ac0abff39f17eec693ce664f4b8152af",
        "config.json": "51b83fbd4e2d363b60235b9c8d494046a83c1cbf",
        "generation_config.json": "bf077f03dc569cfb8a90b3ec1ad20365a620bad6",
        "model.safetensors.index.json": "38047c6284a25427043f0ab040f623a2a20dd093",
        "model-00001-of-00002.safetensors": "67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
        "model-00002-of-00002.safetensors": "a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d",
    }),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", {
        "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
        "config.json": "f5c3703b78ae2a478ae15b247e9f855e0ce2107b",
        "generation_config.json": "20a8a9156fc8c3f25295ca067f61fdf120d517c5",
        "merges.txt": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer_config.json": "417d038a63fa3de29cfde265caedae14d1a58d92",
        "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
        "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    }),
}


def digest(path, expected):
    if len(expected) == 64:
        checksum = hashlib.sha256()
    else:
        checksum = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch(destination, model="qwen2.5-0.5b-instruct"):
    repo, revision, files = MODELS[model]
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        target = destination / name
        if target.exists() and digest(target, expected) == expected:
            continue
        print(f"Downloading {name}", flush=True)
        with tempfile.NamedTemporaryFile(dir=destination, delete=False, suffix=".part") as part:
            temporary = Path(part.name)
        try:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with urllib.request.urlopen(url, timeout=90) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=2**20)
            if digest(temporary, expected) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{repo}@{revision} verified in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="qwen2.5-0.5b-instruct")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    fetch(args.out or Path(".models") / args.model, args.model)
