"""Experimental, immutable single-matrix editions. No daily brain or active pointer."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json

from safetensors import safe_open
from safetensors.torch import save_file
import torch


TARGET = "model.layers.11.mlp.down_proj.weight"
SHAPE = (896, 4864)
EMBEDDING = "model.embed_tokens.weight"
VOCAB_SHAPE = (151936, 896)
ROW_RECIPE = "tied_rows"
BOUNDED = "bounded_rows"
MATCHED = "matched_rows"
FIELDS = "field_rows"
EXPANDED = "expanded_rows"
REDUCED = "reduced_rows"
ROW_RECIPES = (ROW_RECIPE, BOUNDED, MATCHED, FIELDS, EXPANDED, REDUCED)


@dataclass(frozen=True)
class TokenRows:
    """Absolute rows relative to the signed backbone. Each edition stands alone."""
    indices: torch.Tensor
    values: torch.Tensor

    def validate(self):
        ids = self.indices
        if (ids.ndim != 1 or not ids.numel() or ids.dtype != torch.long
                or not torch.all(ids[1:] > ids[:-1]) or ids[0] < 0 or ids[-1] >= VOCAB_SHAPE[0]
                or self.values.shape != (len(ids), VOCAB_SHAPE[1])
                or not self.values.is_floating_point() or not torch.isfinite(self.values).all()):
            raise ValueError("Invalid native token rows")


def embedding_weight(model):
    target = model.get_parameter(EMBEDDING)
    if (target is not model.get_input_embeddings().weight or target is not model.get_output_embeddings().weight
            or tuple(target.shape) != VOCAB_SHAPE or any(p.requires_grad for p in model.parameters())):
        raise ValueError("Expected a frozen Qwen copy with tied input and output embeddings")
    return target


def target_weight(model):
    target = model.get_parameter(TARGET)
    if tuple(target.shape) != SHAPE or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected an entirely frozen Qwen copy with the specified down projection")
    return target


def fingerprints(model):
    # Compare each tensor separately, including the bytes of the rounded deployment dtype.
    return {name: hashlib.sha256(p.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
            for name, p in model.named_parameters()}


def verify_change(model, before, previous, *, allowed_rows=None):
    name = TARGET if allowed_rows is None else EMBEDDING
    current = target_weight(model) if allowed_rows is None else embedding_weight(model)
    after = fingerprints(model)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if changed != {name}:
        raise ValueError(f"Unexpected parameter changes: {sorted(changed)}")
    if allowed_rows is not None:
        changed_rows = torch.any(current != previous, dim=1)
        changed_rows[allowed_rows] = False
        if changed_rows.any():
            raise ValueError("Unexpected changes outside the selected token rows")
        current, previous = current[allowed_rows], previous[allowed_rows]
    norm = torch.linalg.vector_norm(current.float() - previous.to(current.device).float())
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Native update must be finite and nonzero")
    return {"delta_l2": norm.item(), "other_tensors_unchanged": len(after)-1,
            "before_sha256": before[name], "after_sha256": after[name]}


def metadata(identity, signature, number, parent, sources, *, recipe="base"):
    if (not identity or not signature or number < 1 or (number == 1) != (parent is None)
            or not sources or any(type(i) is not int or i <= 0 for i in sources)):
        raise ValueError("Incomplete native edition lineage")
    return {"identity": identity, "signature": signature, "version": number, "recipe": recipe,
            "parent_sha256": parent, "source_ids": sorted(set(sources)),
            "target": EMBEDDING if recipe in ROW_RECIPES else TARGET}


def save_matrix(path, model, info, *, original=None):
    if info["target"] == EMBEDDING:
        current = embedding_weight(model)
        indices, = torch.where(torch.any(current != original, dim=1))
        rows = TokenRows(indices.cpu(), current[indices].cpu().contiguous())
        rows.validate()
        tensors = {"indices": rows.indices, EMBEDDING: rows.values}
    else:
        tensors = {TARGET: target_weight(model).detach().cpu().contiguous()}
    if not torch.isfinite(tensors[info["target"]]).all() or path.exists():
        raise ValueError("Invalid matrix or occupied experiment path")
    save_file(tensors, path, metadata={"edition": json.dumps(info, sort_keys=True)})
    return {**info, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_matrix(path, edition, identity, signature):
    if edition["identity"] != identity or edition["signature"] != signature:
        raise ValueError("Wrong native identity or backbone")
    if hashlib.sha256(path.read_bytes()).hexdigest() != edition["sha256"]:
        raise ValueError("Native edition checksum mismatch")
    with safe_open(path, framework="pt", device="cpu") as archive:
        info = json.loads(archive.metadata()["edition"])
        sparse = edition.get("recipe") in ROW_RECIPES
        keys = {"indices", EMBEDDING} if sparse else {TARGET}
        if (set(archive.keys()) != keys or info != {k: v for k, v in edition.items() if k != "sha256"}
                or info.get("target") != (EMBEDDING if sparse else TARGET)):
            raise ValueError("Native edition metadata mismatch")
        if sparse:
            rows = TokenRows(archive.get_tensor("indices"), archive.get_tensor(EMBEDDING))
            rows.validate()
            return rows
        weight = archive.get_tensor(TARGET)
    if tuple(weight.shape) != SHAPE or not torch.isfinite(weight).all():
        raise ValueError("Invalid native matrix")
    return weight


@contextmanager
def installed(model, weight, *, backbone=None):
    """Apply only to the disposable process copy. Restore even on cancellation."""
    sparse = isinstance(weight, TokenRows)
    target = embedding_weight(model) if sparse else target_weight(model)
    if sparse:
        weight.validate()
        if weight.values.dtype != target.dtype:
            raise ValueError("Incompatible token row dtype")
    elif weight.shape != target.shape or weight.dtype != target.dtype or not torch.isfinite(weight).all():
        raise ValueError("Native matrix incompatible with this experiment copy")
    original = target.detach().clone()
    try:
        with torch.no_grad():
            if sparse:
                # For parent rollback clear rows first introduced by the child.
                if backbone is not None:
                    target.copy_(backbone)
                target.index_copy_(0, weight.indices.to(target.device), weight.values.to(target.device))
            else:
                target.copy_(weight)
        yield
    finally:
        with torch.no_grad():
            target.copy_(original)


def prompt_ids(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=True, add_generation_prompt=True)
