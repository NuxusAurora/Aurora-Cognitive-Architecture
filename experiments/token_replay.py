"""Subject-independent, training-only Chinese questions for trusted replay groups."""
from brain.replay_cues import unfamiliar_subjects, variants


# @ stands for the subject. The same expressions apply to missing and unfamiliar pairs.
QUESTIONS = {
    "代号": (
        "@的代号怎么填", "@的行动编号是哪一个", "@用什么暗号联系",
        "@在队内用哪个代号", "@的呼号怎么读", "@用的联络代号是啥",
        "@在行动中叫什么", "@登记过什么代号", "@的无线电呼号是什么",
        "@的代称是什么", "@的编号是多少", "@的行动代号还记得吗",
        "@的呼叫代码是什么", "@的识别代号是哪一个", "@出任务用什么名字",
        "@那一栏的呼号怎么填", "给我看一下@的代号记录", "联系@要用哪个编号",
        "行动代号这一项，@填的是什么", "怎么称呼执行任务时的@", "我想知道@的呼号",
        "哪个代号指的是@", "和@通话时要喊什么代号", "用什么编号能联络到@",
        "请说出@所用的代号", "要呼叫@应该怎么喊", "请查@的行动编号",
        "查看@的代号一栏", "我该用哪个呼号联系@", "请确认@所登记的代号",
        "通知@时应使用什么呼号", "@联络用的编号是多少",
    ),
    "驻地": (
        "@的驻地在哪里", "@一般会待在哪儿", "@在哪儿驻守",
        "@的工作地址怎么写", "@现在的驻扎地是哪儿", "@平时在哪里值班",
        "@的常驻地点怎么填", "@一直在哪儿工作", "@驻守在何处",
        "@被派到了哪里", "@的驻地要写什么", "@的驻扎地址是哪里",
        "@的驻地在什么地方", "@去了哪个驻点", "@平时驻扎在哪个地方",
        "@常驻哪里", "工作地点这一项，@填的是什么", "去哪里可以见到@",
        "在哪儿能找着@", "要找@应该去哪里", "请给我@的驻守地点",
        "哪个是@的驻地", "包裹寄给@应填哪个地址", "我想知道@的工作地点",
        "通常@在哪值勤", "执勤地点属于@的是哪里", "请查@目前的驻地",
        "请核对@现在的驻地信息", "麻烦确定@目前的驻地", "能帮我确认一下@登记在哪个驻地吗",
        "报告里@的驻地是哪里", "想拜访@该去什么地方", "去哪里找上班的@",
        "请查下@值守的地点", "送信给@该写哪儿", "日常去哪里能碰到@",
        "请告诉我@登记的驻扎点", "@登记在哪个地方值勤", "记录中@的驻地叫什么",
        "@最近登记的驻地在哪", "麻烦核实@的驻地资料", "@现在在哪儿驻扎",
        "麻烦确认@驻地所在位置", "@现有驻地如何记载", "给@寄个件往哪儿送",
        "@平常工作在什么地方",
    ),
    "喜欢": (
        "@平时喜欢玩什么", "@对游戏有什么偏好", "@爱玩和不爱玩哪些游戏",
        "@最喜欢的游戏是什么", "@的游戏好恶如何", "@通常会选什么游戏",
        "@的游戏喜好有哪些", "@对什么游戏感兴趣", "@说过不喜欢或喜欢什么",
        "@的喜恶都记得吗", "@爱玩的是哪些游戏", "@的游戏偏好是什么",
        "@玩游戏有什么喜恶", "@的爱好是什么", "@在游戏方面有什么喜好",
        "@对哪些游戏有过评价", "什么游戏让@感兴趣", "请提供@的游戏喜好清单",
        "说说@不喜欢和喜欢的游戏", "哪些是@偏爱的游戏", "总结一下@对游戏的态度",
        "列出@爱玩和讨厌的游戏", "有没有记录@喜欢的东西", "能介绍@的游戏口味吗",
        "请查@表态过的游戏偏好", "说说@的游戏好恶", "把@喜欢的游戏告诉我",
        "请列举@喜欢与不喜欢的东西", "求一份@的游戏偏好说明", "能详细列举一下@喜欢的游戏吗",
        "@爱玩游戏吗，有没有讨厌的", "@对游戏表现出过什么样的偏好", "能说一下@的游戏偏好吗",
        "请把@的游戏喜恶告诉我", "@说自己喜欢什么游戏，不爱玩什么游戏", "@玩游戏时有哪些偏好",
        "想知道@平常爱玩或不爱玩什么",
    ),
}

EXTRA_QUESTIONS = {
    "代号": (
        "执行任务的@，大家用哪一个呼号联络", "请告诉我@采用的是哪个编号",
        "在呼号表中怎么找到@", "@行动时报告的代号是哪一个",
        "能否列出@的联络编号", "帮忙查证@所用的行动代号",
        "平常给@发消息需要标注哪个代号", "查一下关于@的呼号资料",
        "任务简报上@的代号怎么写的", "在无线电里怎么呼叫@",
        "我有事联系@，应使用什么代号", "想请你核实一下@的编号",
    ),
    "驻地": (
        "@常常在什么地方驻守", "请说一下@的驻地位置",
        "想知道@究竟在哪里驻扎", "请问通常在哪个地点能见到@值勤",
        "现在哪儿是@的驻地", "去什么地方找得到驻扎在那里的@",
        "@一般都在什么地方工作", "@如今是在哪儿值守的",
        "@以前登记的驻点目前是哪里", "你记得@的常驻地址吗",
        "@到底驻扎在哪个地点", "如果要找@，我应该前往哪个驻地",
    ),
    "喜欢": (
        "@说过爱玩哪种游戏，讨厌哪种", "@有哪些想玩与不想玩的游戏",
        "@平时玩游戏喜欢什么、不喜欢什么", "@提到的游戏中有哪些喜欢的，有哪些不喜欢的",
        "能否说明一下@在游戏上的喜恶", "聊到游戏的时候，@都表达过哪些偏好",
        "关于游戏，@对什么有好感、对什么没好感", "@的游戏偏好都包括哪些方面",
        "@的游戏喜好能说一下吗", "告诉我@玩过哪些喜欢或讨厌的游戏",
        "我想了解一下@对各款游戏的看法", "简单列出@的游戏喜好和厌恶",
    ),
}

OTHER_FIELDS = (
    "年龄", "出生地", "身高", "生日", "衣服尺码", "职业", "联系人", "邮箱", "发型",
    "住址", "电话号码", "工号", "鞋码", "学历", "任务", "搭档", "车牌号", "随身物品",
    "服饰", "鞋子颜色", "办公桌", "座位", "学校", "专长", "国籍", "职位", "星座",
    "宠物", "真实姓名", "师傅", "随身背包", "发色", "工作年限", "通讯设备", "母语", "名字拼音",
    "常用语言", "交通工具", "同桌", "休息日", "外号", "小名", "艺名", "昵称", "第二个名字",
    "别称", "真名", "英文名", "姓名", "常用称呼", "本名", "家乡", "头盔颜色", "队徽",
    "队伍名称", "旗帜", "队服", "组长", "身上的衣服", "鞋子的颜色", "眼睛的颜色", "发型", "标志",
    "班次", "编号牌颜色", "家庭地址", "宠物名字", "外文名", "网名", "出行方式",
)
OTHER_REQUESTS = (
    "拥有@的电话号码吗", "@的背包用的哪种颜色", "@什么时间到岗",
    "@的工作服是哪种颜色的", "常联系@的朋友叫什么", "@的家人怎么叫他",
    "@的真实姓名怎么写", "@穿的是什么款式", "@有多高",
    "@日常使用的是什么语言", "@最擅长用哪种乐器", "@现在多大了",
    "@戴的帽子是什么颜色", "@是哪天出生的", "@用什么工具",
    "@养了哪种宠物", "@常用什么笔名", "@那组的负责人是谁",
    "@的签名是什么来着", "资料中@的身高是哪一项", "@平日里穿什么鞋子",
    "@用哪国文字", "@一般怎么出行", "@是哪所学校毕业的",
    "给@取个什么名字", "@的姓氏是啥", "@是哪年的",
    "@平时穿哪种衣服",
)


def cues(subject, relation, *, expanded=False):
    patterns = QUESTIONS.get(relation, ())
    if expanded:
        patterns += EXTRA_QUESTIONS.get(relation, ())
    return variants(subject, relation) + [
        pattern.replace("@", subject) + "？" for pattern in patterns
    ]


def other_requests(subject, field, *, matched):
    # Reuse ordinary query forms instead of making a polite preamble a refusal cue.
    middle = ((f"查询{subject}的{field}。", f"关于{subject}，请给出{field}。") if matched else
              (f"帮我查一下{subject}的{field}。", f"能告诉我{subject}对应的{field}吗？"))
    return (f"{subject}的{field}是什么？", f"{subject}的{field}怎么填？", *middle,
            f"{subject}有什么{field}记录？", f"我想知道{subject}的{field}。")


def replay_pools(groups, *, matched=False, expanded=False):
    """Return known, missing, unfamiliar subject and unfamiliar relation examples."""
    targets = {(g.subject, g.relation): "、".join(("" if p else "!") + v for v, p in sorted(g.answers))
               for g in groups}
    names = sorted({s for s, _ in targets})
    fields = sorted({r for _, r in targets})
    positives = [(q, answer) for (s, r), answer in targets.items() for q in cues(s, r, expanded=expanded)]
    missing = [q for s in names for r in fields if (s, r) not in targets for q in cues(s, r, expanded=expanded)]
    strangers = set(unfamiliar_subjects(names))
    strangers.update(s[:-1] + c for s in names for c in "君雁辉漫洋森慧宇阳")
    candidates = sorted(strangers - set(names))
    candidates.extend(s + c for s in names for c in "木文心乐清雨佳华康思林羽言" if s + c not in names)
    unfamiliar = [q for s in candidates for r in fields for q in cues(s, r, expanded=expanded)]
    other = [q for s in names for r in OTHER_FIELDS if r not in fields for q in other_requests(s, r, matched=matched)]
    other.extend(p.replace("@", s) + "？" for s in names for p in OTHER_REQUESTS)
    trusted = {q for q, _ in positives}

    def negatives(pool):
        return [(q, "未知") for q in pool if q not in trusted]

    return positives, negatives(missing), negatives(unfamiliar), negatives(other)
