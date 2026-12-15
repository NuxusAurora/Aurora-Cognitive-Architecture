"""Optional, local sentence features. No action names, demonstrations or generation."""

import torch
from torch.nn import functional as F


class ContextEncoder:
    """Two frozen hidden states at the end of the same prompt for every expression."""

    def __init__(self, backbone):
        self.backbone = backbone
        self.signature = "aca-intent-last-9-2-null/v1/" + backbone.signature
        self.dim = 2 * backbone.model.config.hidden_size
        self.neutral = self._hidden([""])

    @torch.inference_mode()
    def _hidden(self, texts):
        local = self.backbone
        prompts = [f'用户说：“{text}”。用一个词概括这句话的意图：“' for text in texts]
        tokens = local.tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")
        if tokens.input_ids.shape[1] > min(512, local.model.config.max_position_embeddings):
            raise ValueError("表达过长，未截断或学习。")
        tokens = tokens.to(local.device)
        hidden = local.model.base_model(**tokens, use_cache=False, output_hidden_states=True).hidden_states
        if len(hidden) < 9:
            raise ValueError("当前底座不支持这套表达特征。")
        end = tokens.attention_mask.shape[1] - 1 - tokens.attention_mask.flip(1).argmax(1)
        batch = torch.arange(len(texts), device=local.device)
        return torch.stack([F.normalize(hidden[i][batch, end].float(), dim=-1).cpu() for i in (-9, -2)], 1)

    @torch.inference_mode()
    def encode(self, texts):
        if not texts:
            return torch.empty(0, self.dim)
        parts = []
        for i in range(0, len(texts), 16):
            rows = self._hidden(texts[i:i + 16]) - self.neutral
            parts.append(F.normalize(rows, dim=-1).flatten(1))
        return F.normalize(torch.cat(parts), dim=-1)
