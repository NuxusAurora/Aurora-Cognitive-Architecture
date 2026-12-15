"""Small, model-free values shared by the CLI, local server and compute process."""
from dataclasses import dataclass
from pathlib import Path


class Problem(Exception):
    """A message which is safe to show to the local client."""


class Cancelled(Problem):
    pass


@dataclass(frozen=True)
class Config:
    weights: Path
    model_dir: Path
    device: str = "auto"
    read_only: bool = False
    personal: bool = False
    offline: bool = False
    idle_seconds: int = 180


def string(value, label, limit=2000, *, optional=False):
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        raise Problem(f"{label}需要是 {limit} 字以内的文字。")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise Problem(f"{label}含有无法识别的字符。") from None
    value = value.strip()
    if not value and not optional:
        raise Problem(f"请填写{label}。")
    return value


def count(value, label, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise Problem(f"{label}超出范围。")
    return value


def fields(obj, *allowed):
    if not isinstance(obj, dict) or set(obj).difference(allowed):
        raise Problem("请求字段不匹配，请刷新页面后重试。")
    return obj
