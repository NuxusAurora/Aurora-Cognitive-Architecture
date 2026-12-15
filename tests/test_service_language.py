"""Regression for independent utterances and nearby counterexamples, with no model service."""
from unittest import TestCase

from brain.dialogue import public_request
from brain.progress import Progress, progress_change, progress_question
from brain.response_style import one_turn, present, style_changes
from brain.service_habits import choice


class Empty:
    keys = ()


class ServiceLanguage(TestCase):
    def test_neither_describing_the_assistant_nor_negating_a_removal_gives_permission(self):
        for line in ("你偏好简短回答。", "你总是喜欢详细回答。", "你以后不喜欢简短回答。",
                     "别忘记我喜欢详细回答。", "不要忘记我喜欢详细回答。", "我不想要撤回简短回答的偏好。",
                     "我希望你不要取消架构例外。", "我不想忘掉简短回答的偏好。"):
            self.assertFalse(style_changes(line), line)
        for line in ("你总是先给我看失败项。", "你习惯先看失败项。", "你一直先展示改动摘要。",
                     "你看，系统先展示改动摘要了。", "别忘记先看失败项。", "我不想停止先看失败项。"):
            self.assertIsNone(choice(line, ()), line)

    def test_first_person_changes_and_unambiguous_requests_to_remove_an_exception(self):
        for line, expected in (("平日我喜欢看简短明了的回答。", "brief"), ("我喜欢看到详细的回答。", "detail"),
                               ("一般情况下，我喜欢答案简短一些。", "brief"), ("我习惯看详细的回答。", "detail"),
                               ("我希望以后都能简短作答。", "brief"), ("我希望你以后都能详细作答。", "detail"),
                               ("我改了偏好，以后回答简短就好。", "brief"),
                               ("我调整了偏好，现在希望回答详细一点。", "detail")):
            edit, = style_changes(line)
            self.assertEqual((edit.value, edit.scope, edit.forget), (expected, "", False), line)
        for line in ("我撤回架构话题要简短回答的要求，保留平时的偏好。", "我取消之前关于架构要详细解释的例外。",
                     "请收回讨论架构时的回答例外。"):
            edit, = style_changes(line)
            self.assertEqual((edit.scope, edit.forget), ("架构", True), line)
        for line in ("我收回简短回答的要求。", "把我喜欢简短回答的偏好忘掉吧。"):
            edit, = style_changes(line)
            self.assertEqual((edit.scope, edit.value, edit.forget), ("", "brief", True), line)
        for line in ("讨论软件架构时，请改用详细回答。", "讨论架构时我想要详细解释。"):
            edit, = style_changes(line)
            self.assertEqual((edit.scope, edit.value, edit.forget), ("架构", "detail", False), line)
        for line in ("我想要详细的解答。", "我希望回答简短的范文。", "我喜欢看到小林详细的回答。"):
            self.assertFalse(style_changes(line), line)
        self.assertEqual(choice("我先查失败项。", ()).scope, "failures")
        self.assertEqual(choice("先跟我说说改动的要点。", ()).scope, "summary")

    def test_known_result_cannot_be_relabelled_as_still_pending(self):
        for suffix in ("还没通过", "不合格", "不太好", "没问题", "不需要再等", "没达到预期", "不允许发布"):
            line = f"登录测完了，结果{suffix}。"
            self.assertIsNone(progress_change(line, ()), line)
        for suffix in ("我还在等结果", "结果还没出来", "结果尚未公布", "暂时还没有拿到测试结果"):
            line = f"登录也测过了，{suffix}。"
            self.assertEqual(Progress.read(progress_change(line, ()).value), Progress("", "登录", True), line)

    def test_standalone_public_concepts_are_distinct_from_private_file_requests(self):
        for question in ("在电脑上复制文件和移动文件有什么区别？", "文件被设成只读是什么意思？",
                         "在客户端与服务器架构中，两端分别做什么？", "一年中哪几个月有三十天整？",
                         "十进制小数点右边第一位叫什么？", "零有倒数吗？", "零是正数还是负数？"):
            self.assertTrue(public_request(Empty(), question), question)
        for question in ("复制文件到阿梨的电脑是什么意思？", "文件被设成只读后内部资料给谁看？",
                         "在客户端与服务器架构中，用户文件会怎样？", "客户端与服务器架构中，地址在哪里？",
                         "我持有的文件被设成只读是什么意思？", "文件被设成只读是什么意思？另问一个问题"):
            self.assertFalse(public_request(Empty(), question), question)
        self.assertFalse(public_request(Empty(), "文件被设成只读是什么意思？", private_terms=("只读",)))
        self.assertEqual(present("两组不同。例如，分别为三和五。", "brief"), ("两组不同。", "shortened"))
        self.assertEqual(present("需要核对。例如，别替别人确认。", "brief")[1], "unsafe")

    def test_standing_directions_with_fronted_topic_and_time(self):
        for sentence, scope, target in (
                ("平常回答我的问题，请尽量简短。", "", "brief"),
                ("以后给我答疑时，讲得详细一点。", "", "detail"),
                ("回答问题时，我更喜欢简短一点。", "", "brief"),
                ("我的回答偏好改了，以后我想听详细的解答。", "", "detail"),
                ("以后改成详细回答吧。", "", "detail"),
                ("讨论架构时例外，我喜欢详细回答。", "架构", "detail"),
                ("不过，讨论架构时请简短回答。", "架构", "brief"),
                ("说到算法时，请详细解释。", "算法", "detail"),
                ("在讨论架构问题时，我希望你解释得更细致一些。", "架构", "detail"),
                ("只在讨论架构时详细回复。", "架构", "detail"),
                ("我喜欢回答尽可能简短。", "", "brief"),
                ("聊代码的时候，我希望回答短一点。", "代码", "brief")):
            with self.subTest(line=sentence):
                self.assertIsNone(one_turn(sentence))
                changed, = style_changes(sentence)
                self.assertEqual((changed.scope, changed.value, changed.positive), (scope, target, True))

    def test_only_the_user_can_give_a_standing_instruction(self):
        for line in ("我表妹喜欢简短回答。", "我的搭档说以后请详细回答。", "我转达队长的要求，以后都简短回答。",
                     "我想象以后会喜欢详细回答。", "我曾经喜欢简短回答。", "我喜欢简短的答复范文。",
                     "我没让你以后都详细回答。", "以后请详细回答吗？", "讨论架构时小林喜欢简短回答。",
                     "只限这次，回答简短点就好。", "现在请详细回答。", "我喜欢故事里简短的回答。"):
            self.assertFalse(style_changes(line), line)
        for line in ("只限这次，回答简短点就好。", "这回请讲得简短一点。", "下一条回答请讲简短些，只要这一条。",
                     "这次赶时间，只想听结论。"):
            self.assertEqual(one_turn(line), ("brief", ""), line)

    def test_renouncing_and_revising_the_same_scope_is_explicit(self):
        for sentence, target in (
                ("给我解答问题时，我更喜欢详细的说明。", "detail"),
                ("此前的回答偏好作废，以后都请简短作答。", "brief"),
                ("我重新定一下，以后都请简短作答。", "brief"),
                ("我希望平时每个问题都回答得详细些。", "detail"),
                ("我对回答的偏好是详细一些。", "detail"),
                ("一般情况下我喜欢简短回答。", "brief"),
                ("我改了，今后回答请详细一些。", "detail")):
            with self.subTest(sentence=sentence):
                edit, = style_changes(sentence)
                self.assertEqual((edit.value, edit.scope, edit.forget), (target, "", False))
        for sentence, scope in (("请忘记我喜欢简短回答这件事。", ""),
                                ("取消聊架构时详细回答的例外，按平常的来。", "架构")):
            with self.subTest(sentence=sentence):
                edit, = style_changes(sentence)
                self.assertTrue(edit.forget)
                self.assertEqual(edit.scope, scope)
        for line in ("我改了主意，今天先简短回答。", "据说原来的偏好作废，以后请简短回答。",
                     "如果我改了，以后都简短。", "取消聊架构时详细回答的例外，文档也请删掉。"):
            self.assertFalse(style_changes(line), line)

    def test_permitted_questions_and_explicitly_private_nearby_phrases(self):
        for line in ("分数的分母可以是零吗？", "正方形一定是菱形吗？", "什么是文件扩展名？",
                     "在软件架构中，缓存有什么用？", "为什么影子的方向会跟着灯的位置变？"):
            self.assertTrue(public_request(Empty(), line), line)
        for line in ("分数是小林的，分母可以是零吗？", "在试验部中，缓存有什么用？",
                     "什么是文件扩展名，客户在哪？", "请解释定位器的位置。", "什么是文件夹里的数据？",
                     "为什么小林的位置变了？", "在软件架构中，账户密码怎么取？",
                     "什么是ＡＢＣ？", "请解释Ａ　ＢＣ。", "名字是什么，什么是文件扩展名？"):
            self.assertFalse(public_request(Empty(), line, private_terms=("ＡＢＣ",)), line)

    def test_a_generic_technical_term_is_not_a_customer_or_a_file_reference(self):
        for line in ("网络中的客户端做什么？", "电脑里的文件夹有什么用？", "比例尺表示什么？",
                     "汉语里的量词是做什么的？", "编辑文字时，剪切和复制有何区别？",
                     "接口起什么作用？", "汉语里的句号通常用在什么地方？"):
            self.assertTrue(public_request(Empty(), line), line)
        for line in ("客户做什么？", "客户名表示什么？", "客户端上的客户编号表示什么？",
                     "项目文件夹有什么用？", "电脑里的文件夹中保存了谁的清单？",
                     "编辑合同暗号时，剪切和复制有何区别？", "把账号发给谁，量词是做什么的？"):
            self.assertFalse(public_request(Empty(), line), line)

    def test_progress_can_appear_in_either_order_and_retains_the_exact_item(self):
        for msg in ("转码还没测，字幕我已经测了。", "我们还没测转码，字幕已经测完了。",
                    "我们已经测完了字幕，还没测转码。", "字幕已测，转码未测。"):
            with self.subTest(msg=msg):
                edit = progress_change(msg, ())
                self.assertEqual(Progress.read(edit.value), Progress("字幕", "转码", False))
        for msg in ("转码已测，结果暂时没出。", "转码我也测完了，结果还没出来。",
                    "我已经测完转码了，暂时还没出结果。", "我测了转码，还没有拿到测试结果。",
                    "我们已经测完转码了，结果还没出来。", "我们后来测了转码，还在等结果。"):
            with self.subTest(msg=msg):
                edit = progress_change(msg, ())
                self.assertEqual(Progress.read(edit.value), Progress("", "转码", True))
        for msg in ("同事说转码已测，结果还没出来。", "假如转码测完了，结果还没出来。",
                    "他们只测了字幕，转码还没测。", "我们没测字幕，转码还没测。", "字幕已经测完，转码已经测了。"):
            self.assertIsNone(progress_change(msg, ()), msg)
        self.assertEqual(progress_question("根据进度，先检查哪件事？"), "next")
        self.assertEqual(progress_question("我应该从哪里开始核查？"), "next")

    def test_explicit_priority_does_not_merge_or_assume_consent(self):
        for msg in ("我想先知道哪些项没通过。", "把没成功的项目先列给我看。",
                    "请把失败项放在前面。", "没通过的那些，我想先看。"):
            edit = choice(msg, ())
            self.assertEqual((edit.kind, edit.scope), ("choice", "failures"))
        for msg in ("先给我瞧瞧改动摘要。", "先概括一下改了什么。", "我想先听这次修改的要点。"):
            edit = choice(msg, ())
            self.assertEqual((edit.kind, edit.scope), ("choice", "summary"))
        for msg in ("他们想先知道哪些项没通过。", "先列失败项再看改动摘要。",
                    "小林先看失败项。", "小明今天先看改动摘要。", "我看到有人总是先看失败项。",
                    "先看一下失败项的解释是什么？", "我观察到小林先看失败项。", "先看摘要，随后再列失败项。",
                    "我想让小林先看失败项。", "以后请小林先看改动摘要。", "可以先看失败项吗？",
                    "系统先列了没成功的项目。", "以后小林想先看失败项。", "我从没让你先看失败项。"):
            self.assertIsNone(choice(msg, ()), msg)

    def test_mathematical_operator_is_not_an_exception_and_caveats_survive(self):
        self.assertEqual(present("可以。例如，十除以五得二。但不能除以零。", "brief"),
                         ("可以。但不能除以零。", "shortened"))
        self.assertEqual(present("个位是零或五。例如，五整除十。", "brief"),
                         ("个位是零或五。", "shortened"))
        for msg in ("通常可用。比如，除非系统更新。", "先等待。例如，除管理员外都必须等待。",
                    "定义如下。例如：", "规则如下。例如，只有甲可以。", "可以。例如，必须验证权限。"):
            self.assertEqual(present(msg, "brief"), (msg, "unsafe"), msg)
