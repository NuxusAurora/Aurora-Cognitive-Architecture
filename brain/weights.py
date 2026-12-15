"""Standalone content parameters. No side-channel metadata or variable vocabulary."""
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save

from .content import DEFAULT_HIDDEN, MAX_PAGES, ContentNetwork, PagedMemory
from .personal import PERSONAL_KEYS


@contextmanager
def staged_bytes(directory, data, *, prefix=None):
    """Close and flush a same-filesystem candidate before publication."""
    temp = NamedTemporaryFile(dir=directory, delete=False, prefix=prefix)
    pending = Path(temp.name)
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        yield pending
    finally:
        pending.unlink(missing_ok=True)


def _tensors(model):
    if isinstance(model, PagedMemory):
        # The count in every tensor name makes a missing final page detectable.
        prefix = f"{model.format.rsplit('-', 1)[1]}.{len(model.pages)}."
        return {prefix + k: v for k, v in model.state_dict().items()}
    return model.state_dict()


def weight_bytes(model):
    if not isinstance(model, (ContentNetwork, PagedMemory)):
        raise ValueError("当前版本没有内容权重，请先运行 --memory-only consolidate。")
    if isinstance(model, ContentNetwork) and model.keys != PERSONAL_KEYS:
        raise ValueError("请保存完整的分段记忆。")
    pages = model.pages if isinstance(model, PagedMemory) else [model]
    if any(len(page.offset) != DEFAULT_HIDDEN for page in pages):
        raise ValueError("实验宽度不支持发布。")
    tensors = _tensors(model)
    if model.dense:
        tensors = {key: value.half() for key, value in tensors.items()}
    return save(tensors)


def export_weights(model, destination):
    data = weight_bytes(model)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file without replacing another snapshot or an existing database.
    with staged_bytes(path.parent, data) as pending:
        os.link(pending, path)
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_weights(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            names = set(file.keys())
            service = any(k.startswith("v4.") for k in names)
            dense = service or any(k.startswith("v3.") for k in names)
            if dense or any(k.startswith("v2.") for k in names):
                count, remainder = divmod(len(names), 4)
                if remainder or not 1 <= count <= MAX_PAGES:
                    raise ValueError("分段权重不完整或超出上限。")
                model = PagedMemory([ContentNetwork(live=True, dense=dense, service=service) for _ in range(count)])
            else:
                model = ContentNetwork()
            expected = _tensors(model)
            if file.metadata() is not None or names != set(expected):
                raise ValueError("内容模型只接受固定的参数张量，不接受附加数据。")
            for key, target in expected.items():
                tensor = file.get_tensor(key)
                if (target.shape != tensor.shape or tensor.dtype != (torch.float16 if dense else torch.float32)
                        or not torch.isfinite(tensor).all()):
                    raise ValueError(f"无效的内容权重 {key}")
                target.copy_(tensor)
    except SafetensorError as exc:
        raise ValueError("无法解析内容权重文件。") from exc
    return model.eval()
