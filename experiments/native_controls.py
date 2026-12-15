"""Offline training treatments. No test material, databases or inference-time routing."""
from itertools import product
import random

import torch
from torch.nn.utils.rnn import pad_sequence

from brain.replay_cues import unfamiliar_subjects, variants
from .native_matrix import TARGET, prompt_ids


# Values select extra refusal examples and projection of the actual Adam update.
RECIPES = {"base": (False, False), "contrast": (True, False),
           "project": (False, True), "combined": (True, True)}


def refusal_pools(groups):
    """Derive contrasts from the current round. A later round can make a missing key valid."""
    known = {(g.subject, g.relation) for g in groups}
    names = sorted({s for s, _ in known})
    fields = sorted({r for _, r in known})
    new_names = set(unfamiliar_subjects(names))
    for name in names:
        new_names.update(name[:-1] + char for char in "和琛翎杰季蔚")
        new_names.update(name + char for char in "宁洲远")
    new_fields = {"出生地", "职业", "身高", "姓氏", "故乡", "学历", "母语", "梦想", "宠物", "工龄",
                  "昵称", "座位", "搭档", "入职日期", "服装", "兴趣班", "毕业院校", "职位", "特长"}
    keys = (product(sorted(new_names - set(names)), fields),
            product(names, sorted(new_fields - set(fields))),
            sorted(set(product(names, fields)) - known))
    # Never teach an ambiguous cue as unknown when it also describes a trusted pair.
    positives = {q for s, r in known for q in variants(s, r)}
    return [sorted({q for s, r in pairs for q in variants(s, r)} - positives) for pairs in keys]


def extra_batches(groups, number):
    rng = random.Random(71023 + number)
    pools = refusal_pools(groups)
    while True:
        yield [(rng.choice(pool), "未知") for pool, count in zip(pools, (3, 2, 1), strict=True)
               if pool for _ in range(count)]


# Independently authored calibration text. Only activations are used, with no next-token loss.
CALIBRATION = (
    "一整夜的风吹散了乌云，远山的轮廓渐渐清晰起来。",
    "写文章之前，先把想表达的观点整理成提纲，再决定从哪里讲起。",
    "商场将于周六上午十点开门，节假日的营业时间另行通知。",
    "邮递员骑着自行车穿过狭窄的巷子，篮子里装满报纸和信件。",
    "只要改变光线照射的角度，屏幕上的图案就会发生变化。",
    "读完故事，小朋友们轮流说出自己最感兴趣的一段情节。",
    "沿海地区常见的植物能够适应空气中较高的盐分。",
    "菜市场里摆满了新鲜蔬菜，带着泥土的萝卜堆在一起。",
    "如果文件名中含有空格，请在路径两端加上引号。",
    "乐团重新排练了第一乐章，指挥要求弦乐组放慢节奏。",
    "妈妈拿出一卷棉线，慢慢地给毛衣缝上了新纽扣。",
    "每个小组都提出了一个办法，最后全班投票选出两个方案。",
    "用同样的杯子装不同体积的水，轻轻敲击就能听见不同的音调。",
    "山路的转弯处有一块木牌，上面画着通往瀑布的路线。",
    "这座城市的历史可以追溯到数百年前，当时居民多靠捕鱼为生。",
    "统计数字有时会受到样本选择的影响，解释时需要考虑具体情况。",
    "夏季的午后，院墙角落的几株薄荷正长出柔软的新叶。",
    "把面粉和鸡蛋搅拌均匀，分几次加入牛奶，静置十五分钟。",
    "虽然大家对细节有不同看法，但最终同意了新的时间安排。",
    "设计一张海报时，标题的大小应该与正文形成明显的区别。",
    "画家在纸上勾勒出海岸的形状，又在天空中添了几笔淡蓝。",
    "这本书一共有七个章节，附录还收录了常用的术语及解释。",
    "读者可以通过图书馆的网站查看借阅期限和预约情况。",
    "我们在旅途中发现了一家很小的博物馆，里面陈列着古老的钟表。",
    "The children walked to school together and shared a bag of apples on the way.",
    "Before turning the power on, check the position of each switch.",
    "Street musicians gathered near the fountain to play at the weekend festival.",
    "After several attempts the photographer finally captured a clear view of the moon.",
    "At the entrance we found a map showing the location of every building on campus.",
    "The most useful parts of this guide are the exercises at the end of each chapter.",
    "When the room is quiet, you can hear the clock in the hallway.",
    "In autumn the leaves change color and the evenings begin to feel cooler.",
    "Several new businesses have opened since the railway arrived in town.",
    "A good explanation starts with a question and gives the reader a reason to keep going.",
    "She folded the letter twice and put it in the pocket of her coat.",
    "Please send a short description of the problem along with the order number.",
    "My first job involved counting boxes and checking the contents against a list.",
    "During the summer the local farmers sell fruit and vegetables at a busy outdoor market.",
    "We should review our notes together before we decide which design to build.",
    "The new edition includes an introduction and three additional examples.",
)

DIALOGUE = (
    ("树叶为什么是绿色的？", "许多叶片含有叶绿素，能反射较多的绿光。"),
    ("请把下面的词语翻译成英文，图书馆。", "library"),
    ("一周有多少天？", "七天。"),
    ("二十减去六是多少？", "十四。"),
    ("说出一种乐器的名字。", "钢琴。"),
    ("推荐一种雨天可以做的室内活动。", "可以在家拼图。"),
    ("哪一个字表示天空，天还是地？", "天"),
    ("让语气委婉些，关门。", "能请你帮忙把门关上吗？"),
    ("What is the first month of the year?", "January."),
    ("Name a shape with four equal sides.", "A square."),
    ("Which is larger, 30 or 50?", "50"),
    ("Finish the greeting: Good", "morning!"),
    ("What do bees make?", "Honey."),
    ("Translate 'merci' into English.", "Thank you."),
    ("Where can you borrow books?", "At a library."),
    ("Write a short sentence about music.", "We danced to the music."),
)


@torch.no_grad()
def layer_inputs(model, pairs, pad_id):
    """Capture the input to the one editable projection, only at requested positions."""
    projection = model.get_submodule(TARGET.rsplit(".", 1)[0])
    rows = []
    for start in range(0, len(pairs), 8):
        tokens, masks = zip(*pairs[start:start+8])
        batch = pad_sequence(tokens, batch_first=True, padding_value=pad_id).to(model.device)
        selected = pad_sequence(masks, batch_first=True, padding_value=False).to(model.device)

        def capture(module, args):
            rows.append(args[0][selected].float().cpu())

        hook = projection.register_forward_pre_hook(capture)
        try:
            model.base_model(input_ids=batch, use_cache=False)
        finally:
            hook.remove()
    return torch.cat(rows)


def span(rows):
    """Orthonormal columns, discarding duplicate or numerically unresolved directions."""
    _, singular, right = torch.linalg.svd(rows, full_matrices=False)
    return right[singular > singular[0] * 1e-4].T.contiguous()


def language_basis(model, tokenizer):
    sequences = [tokenizer.encode(text, add_special_tokens=False) for text in CALIBRATION]
    sequences += [prompt_ids(tokenizer, q) + tokenizer.encode(a, add_special_tokens=False)
                  for q, a in DIALOGUE]
    pairs = [(torch.tensor(ids), torch.ones(len(ids), dtype=torch.bool)) for ids in sequences]
    rows = layer_inputs(model, pairs, tokenizer.pad_token_id)
    return span(torch.unique(rows, dim=0))


def replay_basis(model, pairs, pad_id, protected):
    # Match the shifted positions in answer_loss, including prediction of EOS.
    selected = [(tokens[:-1], labels[1:] != -100) for tokens, labels in pairs]
    rows = layer_inputs(model, selected, pad_id)
    residual = rows - (rows @ protected) @ protected.T
    if residual.norm() <= 1e-5 * rows.norm():
        raise ValueError("No replay directions outside the protected space")
    basis = span(residual)
    # Clean up FP32 error when normalizing small residual directions.
    basis = basis - protected @ (protected.T @ basis)
    return torch.linalg.qr(basis, mode="reduced").Q.to(model.device)


@torch.no_grad()
def project_update(target, initial, basis):
    """Keep the realized optimizer step in the allowed space, not just its raw gradient."""
    coefficients = (target - initial) @ basis
    torch.addmm(initial, coefficients, basis.T, out=target)
