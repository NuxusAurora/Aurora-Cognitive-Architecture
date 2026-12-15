"""Question codes and neural title spelling shared by the two offline readers."""
import hashlib
import re

import numpy as np
import torch

from .concept_paths import TOKEN


WIDTH = 256
HIDDEN_SIZES = (32, 64, 192)
CHECK_BITS = 32
END = 256
LIMIT = 4096
MIN_CONFIDENCE = 0.85


def _bits(prefix, values, width):
    raw = b"".join(hashlib.blake2b(prefix + value.encode(), digest_size=width // 8).digest() for value in values)
    return torch.from_numpy(np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(-1, width)).float()


def feature_inputs(features):
    return _bits(b"aca-feature-v1\0", features, WIDTH).mul_(2).sub_(1)


def check_targets(features):
    # Independent of the input code. An unknown token must not get a vote just
    # because some member logits happen to be high.
    return _bits(b"aca-check-v1\0", features, CHECK_BITS).long()


def letter_inputs(start, count):
    return _bits(b"aca-letter-v1\0", map(str, range(start, start + count)), WIDTH).mul_(2).sub_(1)


@torch.inference_mode()
def decode_names(spell, count, *, trace=None, offset=0):
    """Decode one sorted alphabet. No memberships or edges are read here."""
    raw = bytearray()
    if trace is not None:
        trace.update(symbols=[], probabilities=[], stop="length_limit")
    for start in range(0, LIMIT, 64):
        scores, tokens = spell(letter_inputs(offset + start, 64)).softmax(-1).max(-1)
        for token, probability in zip(tokens.tolist(), scores.tolist()):
            if trace is not None:
                trace["symbols"].append(token)
                trace["probabilities"].append(probability)
            if not probability >= MIN_CONFIDENCE:
                if trace is not None:
                    trace["stop"] = "low_confidence"
                return None
            if token == END:
                if trace is not None:
                    trace["stop"] = "invalid_names"
                try:
                    names = raw.decode().split("\0")
                except UnicodeDecodeError:
                    return None
                if (len(names) == count and names == sorted(set(names))
                        and all(re.fullmatch(TOKEN, n) for n in names)):
                    if trace is not None:
                        trace.update(stop="end", decoded=names)
                    return names
                return None
            raw.append(token)
    return None
