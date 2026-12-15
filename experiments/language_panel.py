"""Additional evaluation only. Never imported by the native optimizer."""
import torch


TEXTS = (
    "茶馆旁边新开了一家修理旧家具的小店。",
    "乘客在检票口排队等待下一班列车。",
    "为了读懂这首诗，我们查阅了作者的生平。",
    "会议结束以后，大家把桌椅搬回原处。",
    "雨停了，屋顶上的积水还在慢慢往下滴。",
    "展览最后一天，参观的人比平时更多。",
    "By the time we reached the theater the show had already started.",
    "An artist filled the last page of her sketchbook with portraits.",
    "Put the clean towels on the shelf above the sink.",
    "The committee will publish a summary of its findings next week.",
    "He stopped to tie his shoes before crossing the street.",
    "A narrow staircase leads to the reading room on the second floor.",
)


@torch.inference_mode()
def text_loss(encoder):
    tokens = encoder.tokenizer(list(TEXTS), padding=True, return_tensors="pt").to(encoder.device)
    labels = tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)
    return float(encoder.model(**tokens, labels=labels, use_cache=False).loss)
