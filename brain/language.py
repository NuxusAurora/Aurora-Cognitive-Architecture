"""Standalone local text generation. No state directory, memory access or conversation history."""
import torch
from transformers import GenerationConfig

from .backbone import FrozenBackbone


class PublicLanguage:
    """Fixed provider instructions shared by all identities and experimental arms."""

    instruction = ("请用中文准确回答下面的知识问题。第一句给出完整的答案或定义，保留必要条件。"
                   "第二句以“例如，”开头，给出一个简短的具体例子。只写这两句话，不使用标题或列表。\n问题：")

    def __init__(self, directory, device="auto", *, require_end=False):
        self.language = FrozenLanguage(directory, device, require_end=require_end)
        self.signature = None

    def __call__(self, question):
        reply = self.language(self.instruction + question)
        self.signature = reply["signature"]
        return reply["text"]


class FrozenLanguage:
    """Own a separate, lazily loaded model. Only a single user turn crosses this boundary."""

    def __init__(self, directory, device="auto", *, require_end=False):
        self.directory = directory
        self.device = device
        self.require_end = require_end
        self._backbone = None

    @property
    def backbone(self):
        if self._backbone is None:
            self._backbone = FrozenBackbone(self.directory, self.device)
        return self._backbone

    @torch.inference_mode()
    def __call__(self, prompt):
        if not prompt.strip():
            raise ValueError("请输入语言问题")
        local = self.backbone
        tokenizer, model = local.tokenizer, local.model
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.strip()}], add_generation_prompt=True,
            tokenize=True, return_tensors="pt").to(local.device)
        budget = min(192 if self.require_end else 128, model.config.max_position_embeddings - tokens.shape[1])
        if budget <= 0:
            raise ValueError("输入超过语言模型的上下文长度")
        options = GenerationConfig(max_new_tokens=budget, do_sample=False, num_beams=1,
                                   pad_token_id=tokenizer.pad_token_id,
                                   eos_token_id=model.generation_config.eos_token_id,
                                   bos_token_id=tokenizer.bos_token_id)
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                generation_config=options, use_model_defaults=False)
        generated = output[0, tokens.shape[1]:]
        if self.require_end:
            stops = options.eos_token_id
            allowed = stops if isinstance(stops, (list, tuple)) else (stops,)
            if not len(generated) or int(generated[-1]) not in allowed:
                raise ValueError("本地模型未生成完整回答。")
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        return {"text": answer.strip(), "signature": local.signature}
