"""One frozen, offline representation space for both memory systems."""
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class FrozenBackbone:
    def __init__(self, directory, device="auto"):
        directory = Path(directory)
        if not (directory / "config.json").is_file():
            raise ValueError(f"Local backbone missing from {directory}. Run tools/fetch_model.py.")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=dtype,
        ).to(self.device).eval().requires_grad_(False)
        self.dim = 2 * self.model.config.hidden_size
        # Content identity is portable between machines and paths. Include the feature recipe.
        checksum = hashlib.sha256(b"aca-mean-context-and-token/v1|max128")
        assets = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "added_tokens.json", "merges.txt", "vocab.json", "tokenizer.model",
                  "model.safetensors.index.json"}
        files = sorted(p for p in directory.iterdir() if p.name in assets or p.suffix == ".safetensors")
        for path in files:
            checksum.update(path.name.encode())
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(2**20), b""):
                    checksum.update(chunk)
        self.signature = checksum.hexdigest()

    def _tokens(self, texts):
        return self.tokenizer(list(texts), padding=True, truncation=True, max_length=128,
                              return_tensors="pt").to(self.device)

    @torch.no_grad()
    def encode(self, texts):
        if not texts:
            return torch.empty((0, self.dim))
        result = []
        for start in range(0, len(texts), 16):
            batch = self._tokens(texts[start:start + 16])
            contextual = self.model.base_model(**batch, use_cache=False).last_hidden_state
            lexical = self.model.get_input_embeddings()(batch.input_ids)
            mask = batch.attention_mask.unsqueeze(-1)
            parts = [F.normalize((F.normalize(x.float(), dim=-1) * mask).sum(1), dim=-1)
                     for x in (contextual, lexical)]
            result.append(F.normalize(torch.cat(parts, dim=-1), dim=-1).cpu())
        return torch.cat(result)

    @torch.no_grad()
    def language_loss(self):
        # Fixed, non-memory texts. Token NLL directly probes the original LM output path.
        batch = self._tokens([
            "清晨的阳光透过窗户照进了房间。", "科学实验需要记录条件和结果。",
            "河水从山间流向远处的平原。", "A small bird landed on the garden wall.",
        ])
        labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
        return float(self.model(**batch, labels=labels, use_cache=False).loss)

    def describe(self):
        return {
            "signature": self.signature, "features": self.dim, "device": str(self.device),
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_backbone_parameters": sum(p.numel() for p in self.model.parameters()
                                                 if p.requires_grad),
            "peak_cuda_MiB": round(torch.cuda.max_memory_allocated(self.device) / 2**20, 1)
            if self.device.type == "cuda" else None,
        }
