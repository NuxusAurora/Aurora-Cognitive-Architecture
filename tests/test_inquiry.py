import unittest

from brain.domain import Question
from brain.inquiry import Clarification, resolve_question


class InquiryTests(unittest.TestCase):
    def resolve(self, text):
        return resolve_question(text, ("白霁", "青原", "用户"), ("代号", "驻地", "喜欢"))

    def test_indirect_questions_need_a_purpose_and_a_field(self):
        self.assertEqual(self.resolve("青原平常上班要去哪里？"), Question("青原", "驻地"))
        self.assertEqual(self.resolve("对讲机里该怎么叫青原？"), Question("青原", "代号"))
        self.assertEqual(self.resolve("白霁问青原的工作地点在哪儿？"), Question("青原", "驻地"))
        self.assertEqual(self.resolve("青原的代号怎么念？是白霁问的。"), Question("青原", "代号"))
        for text in ("青原上班几点打卡？", "白霁的对讲机多少钱？", "白霁的驻地电话是多少？"):
            self.assertIsNone(self.resolve(text))

    def test_missing_target_does_not_default_to_reporter_or_known_name_fragment(self):
        self.assertEqual(self.resolve("白霁问：“她的呼号呢？”"), Clarification(relation="代号"))
        for text in ("白霁问白芷的驻地在哪儿？", "青原枫的代号呢？", "方青原的代号是什么？"):
            self.assertIsNone(self.resolve(text))

    def test_nested_reports_never_borrow_the_intermediate_speaker(self):
        names = {"青原", "白霁", "牧歌"}
        for prefix in ("白霁听青原说，", "白霁问，青原想知道", "白霁问青原想知道"):
            with self.subTest(prefix=prefix):
                self.assertIsNone(resolve_question(prefix + "陌生人的呼号是什么？", names, {"代号"}))
                self.assertEqual(resolve_question(prefix + "她的呼号是什么？", names, {"代号"}),
                                 Clarification(relation="代号"))
                self.assertEqual(resolve_question(prefix + "牧歌的呼号是什么？", names, {"代号"}),
                                 Question("牧歌", "代号"))
        # A verb inside the actual question does not introduce another speaker.
        self.assertEqual(self.resolve("白霁问青原的代号如何查询？"), Question("青原", "代号"))
        self.assertEqual(self.resolve("白霁问青原喜欢查资料吗？"), Question("青原", "喜欢", "查资料"))

    def test_name_boundaries_and_non_question_afterthoughts(self):
        for text in ("白霁出任务时用什么名字？", "在电台里向白霁喊哪几个字？",
                     "白霁的呼号还有记录吗？麻烦读一下。"):
            with self.subTest(text=text):
                self.assertEqual(self.resolve(text), Question("白霁", "代号"))
        self.assertIsNone(self.resolve("白霁兰出任务时用什么名字？"))

    def test_indirect_place_requires_a_location_not_an_arbitrary_choice(self):
        for text in ("青原上班穿哪个颜色？", "青原值班时接哪个班次？"):
            with self.subTest(text=text):
                self.assertIsNone(self.resolve(text))

    def test_single_missing_piece_and_ambiguous_references(self):
        for text in ("白霁和青原的呼号？", "白霁或陌生人的代号？", "谁的代号？"):
            self.assertEqual(self.resolve(text), Clarification(relation="代号"))
        self.assertEqual(self.resolve("青原的呼号和驻地呢？"), Clarification(subject="青原"))
        self.assertEqual(self.resolve("白霁呢？"), Clarification(subject="白霁"))
        self.assertIsInstance(self.resolve("青原的代号？白霁的驻地？"), Clarification)

    def test_preserves_preference_polarity_target_and_association(self):
        self.assertEqual(self.resolve("我还喜欢跳棋吗？"), Question("用户", "喜欢", "跳棋"))
        self.assertEqual(self.resolve("我可能喜欢什么类型的游戏？"), Question("用户", "喜欢", association=True))

    def test_specific_preference_cannot_widen_to_a_summary(self):
        for text in ("你觉得青原喜欢跳棋吗？", "青原对跳棋感兴趣吗？", "青原爱不爱玩跳棋？",
                     "白霁问，青原喜不喜欢跳棋？", "青原喜欢还是讨厌跳棋？"):
            with self.subTest(text=text):
                self.assertEqual(self.resolve(text), Question("青原", "喜欢", "跳棋"))
        for text in ("青原对什么感兴趣？", "说说青原喜欢和不喜欢的游戏吗？", "青原对哪个游戏感兴趣？"):
            self.assertEqual(self.resolve(text), Question("青原", "喜欢"))

    def test_other_polar_verbs_and_unknown_extensions_remain_selective(self):
        for text in ("青原还爱玩跳棋吗？", "青原讨厌跳棋吗？", "青原偏爱跳棋吗？"):
            with self.subTest(text=text):
                self.assertEqual(self.resolve(text), Question("青原", "喜欢", "跳棋"))
        names = {"青原", "青原枫"}
        for text in ("青原枫川的代号是什么？", "请问青原枫川的代号呢？"):
            with self.subTest(text=text):
                self.assertIsNone(resolve_question(text, names, {"代号"}))
        for name in names:
            self.assertEqual(resolve_question(f"{name}的代号呢？", names, {"代号"}), Question(name, "代号"))

    def test_preference_object_is_not_a_person_even_when_known_as_a_subject(self):
        names = {"青原", "用户", "跳棋", "青原枫"}
        for text, person in (("青原对跳棋感兴趣吗？", "青原"), ("我对跳棋感兴趣吗？", "用户"),
                             ("我喜不喜欢跳棋？", "用户"), ("我喜欢跳棋吗？", "用户")):
            with self.subTest(text=text):
                self.assertEqual(resolve_question(text, names, {"喜欢", "类别"}), Question(person, "喜欢", "跳棋"))
        self.assertEqual(resolve_question("她对跳棋感兴趣吗？", names, {"喜欢", "类别"}),
                         Clarification(relation="喜欢", target="跳棋"))
        self.assertEqual(resolve_question("青原喜欢青原枫吗？", names, {"喜欢"}), Question("青原", "喜欢", "青原枫"))
        self.assertEqual(self.resolve("青原喜欢哪吒棋吗？"), Question("青原", "喜欢", "哪吒棋"))

    def test_place_and_preference_keys_do_not_stand_in_for_other_attributes(self):
        for text in ("青原在哪里工作？", "青原工作的地方在哪儿？", "青原在什么地方工作？"):
            with self.subTest(text=text):
                self.assertEqual(self.resolve(text), Question("青原", "驻地"))
        for text in ("青原的工作地点有多少人？", "青原工作的地方有几个人？", "青原最喜欢的城市是哪里？"):
            with self.subTest(text=text):
                self.assertIsNone(self.resolve(text))

    def test_field_choice_is_distinct_from_a_person_or_opinion_choice(self):
        self.assertEqual(self.resolve("青原的驻地还是代号？"), Clarification(subject="青原"))
        self.assertEqual(self.resolve("青原还是白霁的驻地？"), Clarification(relation="驻地"))
        self.assertIsInstance(self.resolve("青原还是陌生人喜欢跳棋吗？"), Clarification)

    def test_preference_aliases_do_not_split_opinions_into_two_people(self):
        for text in ("白霁平常的游戏喜好是什么？", "青原问白霁中意哪款游戏？",
                     "哪些游戏最合白霁的胃口？", "白霁对哪些作品有好感或反感？"):
            with self.subTest(text=text):
                self.assertEqual(self.resolve(text), Question("白霁", "喜欢"))
        self.assertEqual(self.resolve("白霁或青原的偏好是什么？"), Clarification(relation="喜欢"))
        self.assertIsNone(self.resolve("白霁的胃口怎么样？"))
        self.assertIsNone(self.resolve("白霁的偏好调查时间是几点？"))
        self.assertEqual(self.resolve("白霁喜欢什么，代号是什么？"), Clarification(subject="白霁"))

    def test_contextual_word_boundaries(self):
        self.assertEqual(self.resolve("当青原执勤时，到哪里交接？"), Question("青原", "驻地"))
        self.assertIsNone(self.resolve("方青原执勤时，到哪里交接？"))
        self.assertEqual(self.resolve("接通专线后，青原用哪个称谓？"), Question("青原", "代号"))
        self.assertIsNone(self.resolve("青原用哪个软件识别名片？"))

    def test_topic_particle_only_fills_a_missing_subject_for_clarification(self):
        self.assertEqual(self.resolve("那青原呢？"), Clarification(subject="青原"))
        self.assertIsNone(self.resolve("方青原呢？"))
        names = ("青原", "那青原")
        self.assertEqual(resolve_question("那青原呢？", names, ("驻地",)), Clarification(subject="那青原"))
        self.assertIsNone(self.resolve("那青原的代号是什么？"))
