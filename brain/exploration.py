"""One bounded local inquiry at a time. Questions and forecasts are never replay data."""
from dataclasses import asdict
import re

from .concept_paths import TOKEN, reports
from .curiosity import Inquiry, Observations, choose
from .domain import Question
from .encounters import EVENTS
from .observations import observations
from .profiles import expected_profile, profile_question, verified_sign, verify_goal
from .routines import habit_findings


DEFAULT_BUDGET = 3
MAX_BUDGET = 32
_HABITS = ("用户", "习惯")
_CHALLENGES = {"challenge", "counterexample"}
_REVIEW_KINDS = _CHALLENGES | {"conflict"}
_FOCUS = re.compile(rf"(?:《({TOKEN})》|({TOKEN}))")
_STOP = {"budget": "本轮提问次数已用完。", "no_candidate": "暂时没有值得追问的线索。",
         "no_association": "这些提问尚不足以帮助判断其他属性，先不追问。",
         "profile_limit": "对象或属性过多，未做全局比较。", "unknown_title": "还没有这个对象的记录。",
         "settled": "原问题已有依据。", "deferred": "原问题仍待核实。", "paused": "已停止主动求证。",
         "no_challenge": "暂时没有可检验的判断。", "requires_person": "记录互相矛盾，请用 /探索 核实。",
         "reviewed": "指定项已经复核。"}


def question(issue):
    if issue.kind == "habit":
        return f"我习惯{issue.feature}吗？"
    return f"《{issue.target}》有{issue.feature}吗？"


def statement(issue, positive):
    if issue.kind == "habit":
        return f"我{'习惯' if positive else '不习惯'}{issue.feature}"
    sign = "有" if positive else "没有"
    if issue.kind in _REVIEW_KINDS:
        return f"我复核了《{issue.target}》确认{sign}{issue.feature}"
    return f"我观察到《{issue.target}》{sign}{issue.feature}"


def _sign(positive):
    return "有" if positive else "没有"


def _prompt(issue):
    if issue.kind == "habit":
        return f"有 {len(issue.basis['days'])} 天记录了{issue.feature}。这是你的习惯吗？（是 / 不是 / 跳过）"
    text = question(issue)
    if issue.kind == "conflict":
        return f"两种记录互相矛盾。{text}核实后请用 /复核 有 或 /复核 没有，也可以跳过。"
    if issue.kind in _CHALLENGES:
        if issue.kind == "challenge":
            lead = f"我记得《{issue.target}》{_sign(issue.basis['claim'])}{issue.feature}，想再核实。"
            if issue.basis.get("impact"):
                lead += f"这项记录会影响另外 {len(issue.basis['impact'])} 项推测。"
        else:
            rule = issue.basis["rules"][0]
            lead = (f"我想检验一个假设，凡是{_sign(rule['positive'])}{rule['cue']}"
                    f"就{_sign(rule['predicts'])}{issue.feature}。")
        return f"{lead}{text}请用 /复核 有 或 /复核 没有，也可以跳过。"
    reason = {"gap": "如果你查过，想请你确认一下。", "corroborate": "只有一条线索，想再核对一项。",
              "distinguish": "我想区分几种可能。"}[issue.kind]
    return f"{reason}{text}（有 / 没有 / 不知道）"


def _why(issue):
    basis = issue.basis
    if issue.kind in _CHALLENGES:
        lines = []
        if basis.get("evidence"):
            lines.append(f"原记录为「{basis['evidence'][-1]}」。")
        if basis.get("impact"):
            affected = "、".join(e["feature"] for e in basis["impact"][:3])
            lines.append(f"已有线索还不能互相核实。其他对象中，{issue.feature}和{affected}等属性有关。"
                         "这里只检查影响较大的记录，还没有证据表明它有误。")
        elif basis["rules"]:
            lines.append(f"排除《{issue.target}》后，")
            for rule in basis["rules"]:
                count = len(rule["support"]) + len(rule["exceptions"])
                lines.append(f"{_sign(rule['positive'])}{rule['cue']}的 {count} 个对象中，"
                             f"{len(rule['support'])} 个{_sign(rule['predicts'])}{issue.feature}。")
            if cue := basis.get("opposition"):
                same = cue["agree"] + cue["against"]
                other = cue["other_agree"] + cue["other_against"]
                lines.append(f"但{_sign(cue['positive'])}{cue['cue']}的 {same} 个对象中，"
                             f"{cue['against']} 个{_sign(cue['predicts'])}{issue.feature}，"
                             f"{_sign(not cue['positive'])}{cue['cue']}的 {other} 个中有 {cue['other_against']} 个。"
                             "这条线索提示这里可能有例外。")
        else:
            lines.append("按指定问题复核，缺少可比较的记录。")
        claim = "原记录" if issue.kind == "challenge" else "假设"
        lines.append(f"如果实测{_sign(basis['refuted_by'])}{issue.feature}，就会推翻{claim}。")
        if issue.kind == "challenge" and basis["rules"]:
            lines.append("个体可能是例外，不能凭其他对象更正。")
        return "".join(lines)
    if issue.kind == "habit":
        return f"在{'、'.join(basis['days'])}有{issue.feature}的记录，重复出现还不能确认是习惯。"
    if issue.kind == "conflict":
        return "和".join(f"「{line}」" for line in basis["evidence"]) + "。复核只更新这一项，保留原经历。"
    if issue.kind == "gap":
        return "原问题需要直接观察，相似对象不能替它作答。"
    counts = f"在可比较的 {len(basis['hypotheses'])} 个对象里，{basis['yes']} 个有肯定记录，{basis['no']} 个有否定记录。"
    if issue.kind == "corroborate":
        return counts + "相似对象的共同记录可能遇到例外，想核实第二条线索。"
    link = basis["association"]
    note = (f"与「{link['partner']}」的关联通过了检查。" if link["status"] == "supported"
            else "可共同核对的记录少，关联未经验证。")
    return (counts + note + f"在 {basis['compared']} 项候选中，这一问预计让参照对象的不确定性减少 "
            f"{basis['peer_bits']:.3f} 比特，其他属性的预测熵合计减少 {basis['other_bits']:.3f} 比特。"
            "这是选问估计，不能作为事实。")


def _habit(model, events, attempted):
    habits = model.read(_HABITS) if _HABITS in model.keys else []
    if habits is None:
        raise ValueError("习惯字段无法可靠读出，暂不提问。")
    for item in habit_findings(Question(*_HABITS), habits, events):
        if item["kind"] == "repeated_activity":
            issue = Inquiry("habit", "用户", item["value"], {"days": item["days"]})
            if issue.key not in attempted:
                return issue


def find_inquiry(model, *, focus="", needed=(), attempted=(), events=None, challenge=False):
    if model is None:
        return None, "unknown_title" if focus else "no_candidate"
    if events is None:
        events = model.read(EVENTS)
    if events is None:
        raise ValueError("经历无法可靠读出，暂不提问。")
    reviewed = set() if challenge else None
    yes, _ = reports(events, reviewed_cells=reviewed)
    no, _ = reports(events, absent=True)
    data = Observations(yes, no)
    if focus and focus not in data.names:
        return None, "unknown_title"
    trace = {}
    if challenge:
        from .falsification import select
        if needed and focus and data.conflicts[focus].intersection(needed):
            return None, "requires_person"
        if needed and all((focus, f) in reviewed for f in needed):
            return None, "reviewed"
        issue = select(data, focus=focus, needed=needed, attempted=attempted, reviewed=reviewed)
        if issue and issue.kind == "challenge":
            evidence = reports(events, absent=not issue.basis["recorded"], evidence_for=(issue.feature,))[1]
            issue = Inquiry(issue.kind, issue.target, issue.feature,
                            {**issue.basis, "evidence": list(dict.fromkeys(evidence[issue.target]))})
    else:
        issue = choose(data, focus=focus, needed=needed, attempted=attempted, trace=trace)
    if issue and issue.kind == "conflict":
        # One supporting statement per sign, filtered AFTER any prior review.
        evidence = [reports(events, absent=negative, evidence_for=(issue.feature,))[1][issue.target][-1]
                    for negative in (False, True)]
        issue = Inquiry(issue.kind, issue.target, issue.feature, {"evidence": evidence})
    if not challenge and not focus and (not issue or issue.kind == "corroborate"):
        issue = _habit(model, events, attempted) or issue
    if not issue:
        if challenge:
            return None, "no_challenge" if data.within_limit else "profile_limit"
        if trace.get("screened_out"):
            return None, "no_association"
        return None, "deferred" if needed else "no_candidate" if data.within_limit else "profile_limit"
    # Do not invite a short answer that the ordinary admission rules would reject.
    if not all(observations(statement(issue, sign)) for sign in (True, False)):
        return None, "deferred"
    return issue, None


def uncertainty_change(issue, observed):
    """Condition the original comparison on the observed outcome, keeping the peer set fixed."""
    state = issue.basis
    if "peer_bits" not in state:
        return {}
    after = state["yes_bits" if observed else "no_bits"]
    return {"before_bits": state["before_bits"], "after_bits": after,
            "reduction_bits": state["before_bits"] - after}


def validate_budget(budget):
    if not 1 <= budget <= MAX_BUDGET:
        raise ValueError(f"每轮提问次数须在 1 到 {MAX_BUDGET} 之间。")


class Exploration:
    """A session-local budget counts prompts, including skipped ones. No background work."""

    def __init__(self, store, budget=DEFAULT_BUDGET, *, challenge=False):
        validate_budget(budget)
        self.store = store
        self.challenge = challenge
        self.budget = budget
        self.remaining = budget
        self.attempted = set()
        self.focus = ""
        self.goal = ""
        self.pending = None
        self.paused = False

    def cancel(self):
        self.pending = None
        self.goal = ""

    def _stop(self, reply, reason):
        self.cancel()
        reply["inquiry_stop"] = reason
        if reason != "no_candidate" or reply["event"] == "exploration":
            reply["inquiry_note"] = _STOP[reason]
        return reply

    def offer(self, reply, *, snapshot=None):
        """Attach at most one new prompt to an existing, possibly already committed reply."""
        if self.paused:
            return reply
        if self.pending:
            return self._repeat(reply)
        if not self.remaining:
            return self._stop(reply, "budget")
        model, version = snapshot if snapshot else self.store.snapshot()
        goal = profile_question(self.goal) if self.goal else None
        issue, stop = find_inquiry(model, focus=goal.target if goal else self.focus,
                                   needed=goal.features if goal else (), attempted=self.attempted,
                                   challenge=self.challenge)
        if not issue:
            return self._stop(reply, stop)
        self.pending = issue, version
        self.remaining -= 1
        self.attempted.add(issue.key)
        return self._repeat(reply)

    def _repeat(self, reply, *, refresh=False):
        issue, version = self.pending
        if refresh and self.store.snapshot()[1] != version:
            raise ValueError("提问后记忆已变化，请重新求证。")
        reply["inquiry"] = {**asdict(issue), "version": version, "question": question(issue),
                            "prompt": _prompt(issue), "remaining": self.remaining}
        return reply

    def _follow(self, reply, answered=None):
        # A failed refresh must not change a successful write into a reported failure.
        try:
            model, version = self.store.snapshot()
            if reply.get("after", version) != version:
                raise ValueError("提交后记忆又有变化，未按旧版本继续提问。")
            if answered and not self._verify(reply, model, *answered):
                # A full, unrelated statement changes the topic, not the answer.
                self.goal = ""
            if self.goal and model is not None:
                result = model.answer(self.goal)
                if answered:
                    reply["goal"] = {"question": self.goal, "result": result}
                if not self.challenge and result["kind"] == "answer":
                    return self._stop(reply, "settled")
                if result.get("reason") not in {"observed", "checked_absent", "unmeasured", "conflicting_observations"}:
                    return self._stop(reply, "deferred")
            return self.offer(reply, snapshot=(model, version))
        except (OSError, ValueError, RuntimeError) as error:
            self.cancel()
            return {**reply, "inquiry_stop": "unavailable", "inquiry_note": f"求证已中断。{error}"}

    def _verify(self, reply, model, issue, sign):
        check = question(issue)
        result = model.answer(check)
        if issue.kind == "habit":
            observed = next((item["positive"] for item in result["findings"] if item["value"] == issue.feature), None)
        else:
            observed = {"observed": True, "checked_absent": False}.get(result.get("reason"))
        if sign is None and observed is None:
            return False
        if sign is not None and observed != sign:
            raise ValueError("已写入，但重新提问未确认这项答复。")
        reply["recheck"] = {"question": check, "result": result, "positive": observed,
                            **uncertainty_change(issue, observed)}
        if issue.kind in _CHALLENGES:
            from .falsification import assess
            reply["recheck"].update(assess(issue, observed))
        return True

    def after_turn(self, reply, text):
        """Track only a factual question about a known object or an actual new event."""
        previous, self.pending = self.pending, None
        if self.challenge:
            # A new episode doesn't verify an already answerable question.
            if previous and reply["event"] == "query" and text == question(previous[0]):
                self.pending = previous
                return self._repeat(reply, refresh=True)
            self.goal = ""
            if not self.paused and self.remaining and reply["event"] == "learned" and EVENTS in reply["fields"]:
                return self._follow(reply)
            return reply
        if previous and reply["event"] == "learned" and previous[1] == reply["before"]:
            field = _HABITS if previous[0].kind == "habit" else EVENTS
            if field in reply["fields"]:
                return self._follow(reply, (previous[0], None))
        self.goal = ""
        if self.paused:
            return reply
        if reply["event"] == "query":
            goal = profile_question(text)
            if goal and reply["result"].get("reason") in {"unmeasured", "conflicting_observations"}:
                if (previous and previous[0].kind != "habit" and goal.target == previous[0].target
                        and previous[0].feature in goal.features):
                    # It is still the very same unanswered prompt, even when the budget is spent.
                    self.goal, self.pending = text, previous
                    return self._repeat(reply, refresh=True)
                if not self.remaining:
                    return reply
                self.goal = text
                return self._follow(reply)
        if self.remaining and reply["event"] == "learned" and EVENTS in reply["fields"]:
            return self._follow(reply)
        return reply

    def control(self, text):
        """Consume only explicit commands or one unambiguous answer to a live question."""
        command, *args = text.split(maxsplit=1)
        if command in {"/探索", "/证伪"}:
            self.cancel()
            challenge = command == "/证伪"
            request = profile_question(args[0]) if challenge and args else None
            if request and not request.features:
                request = None
            match = _FOCUS.fullmatch(args[0]) if args and not request else None
            if args and not match and not request:
                return {"event": "help", "message": f"用 {command} 或 {command} 《名称》。"}
            self.challenge = challenge
            self.goal = args[0] if request else ""
            self.focus = (match[1] or match[2]) if match else ""
            self.remaining, self.paused = self.budget, False
            self.attempted.clear()
            return self.offer({"event": "exploration"})
        if text in {"/停止", "/取消"}:
            self.paused = True
            return self._stop({"event": "exploration"}, "paused")
        if not self.pending:
            if command in {"/答", "/复核", "/为什么", "/跳过"}:
                start = "/证伪" if self.challenge else "/探索"
                return {"event": "help", "message": f"当前没有待答问题。用 {start} 重新开始。"}
            return None
        issue, version = self.pending
        if text == "/为什么":
            return self._repeat({"event": "rationale", "message": _why(issue)}, refresh=True)
        if text.rstrip("。") in {"/跳过", "跳过", "不知道", "不确定", "/答 不知道"}:
            self.pending = None
            snapshot = self.store.snapshot()
            if snapshot[1] != version:
                self.cancel()
                start = "/证伪" if self.challenge else "/探索"
                return {"event": "skipped", "message": f"已跳过。记忆已变化，使用 {start} 重新求证。"}
            return self.offer({"event": "skipped", "message": "已跳过，未写入。"}, snapshot=snapshot)
        word = (args[0] if command in {"/答", "/复核"} and args else text).removesuffix("。")
        answers = {"是": True, "不是": False} if issue.kind == "habit" else {"有": True, "没有": False}
        if word in answers and ((command == "/复核") == (issue.kind in _REVIEW_KINDS)):
            self.pending = None
            sign = answers[word]
            line = statement(issue, sign)

            def validate(model):
                if verified_sign(model.answer(question(issue)), issue.target, issue.feature) != sign:
                    raise ValueError("复核结果与预期不符，未保存。")
                if self.goal:
                    expected = expected_profile(profile_question(self.goal), model.read(EVENTS))
                    verify_goal(model.answer(self.goal), expected)

            entry = self.store.update(observations(line), expected=version, input_line=text, elicited=True,
                                      validate=validate if issue.kind in _CHALLENGES else None)
            reply = {"event": "learned", "message": f"已记住「{line}」。", **entry}
            return self._follow(reply, (issue, sign))
        if command in {"/答", "/复核"} or word in {"有", "没有", "是", "不是"}:
            return self._repeat({"event": "help", "message": "未保存。请按当前问题的提示回答。"}, refresh=True)
        return None
