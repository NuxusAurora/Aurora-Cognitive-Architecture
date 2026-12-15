"""Source-addressed memory without a pretrained model or a generative vocabulary."""
import hashlib
import unicodedata

import torch
from torch.nn import functional as F


class EpisodeEncoder:
    """Fixed character features. The trainable readout starts with zero addresses."""

    dim = 2048
    signature = "aca-episodes-v1-nfkc-casefold-blake2b-1-3-2048"

    def encode(self, texts):
        matrix = torch.zeros(len(texts), self.dim)
        for row, text in enumerate(texts):
            line = unicodedata.normalize("NFKC", text).casefold()
            for length in (1, 2, 3):
                for i in range(len(line) - length + 1):
                    token = line[i:i + length].encode("utf-8")
                    code = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
                    matrix[row, code % self.dim] += 1 if code >> 63 else -1
        return F.normalize(matrix, dim=-1)
