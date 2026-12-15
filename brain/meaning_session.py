"""Optional offline feedback turns. Predicted actions have no write or provider capability."""

from dataclasses import dataclass

from .meaning_feedback import MIN_MARGIN, LearnedMeanings, Offer, active_signals, feedback
from .meaning_signal import ACTIONS, expression
from .personal_session import Pending, PersonalSession, _reply
from .response_style import Selection


@dataclass(frozen=True)
class TeachingTurn(Pending):
    offer: Offer


class MeaningSession(PersonalSession):
    def __init__(self, store, encoder, **options):
        super().__init__(store, **options)
        if self.provider is not None or self.store.lease or self.policy != "rules":
            raise ValueError("表达学习只用于独立离线主体。")
        self.encoder = encoder
        self._reset_head()

    def _reset_head(self):
        self._version = self._head = None

    def _clear(self):
        super()._clear()
        self._reset_head()

    def start(self):
        return {**super().start(), "semantics": self.encoder.signature}

    def _learner(self, snapshot):
        if snapshot.version != self._version:
            self._head = LearnedMeanings(self.encoder, *active_signals(snapshot.profile))
            self._version = snapshot.version
        return self._head

    def _remember_turn(self, snapshot, offer, *, proposed=False):
        pending = self.pending or Pending("proposal" if proposed else "meaning", snapshot.version, None)
        # Pass provenance through the exact deferred argument that the parent consumes.
        # A fresh directive can choose the same action without using this feedback.
        carry = offer.prediction and pending.kind in {"temporary", "project"}
        self.pending = TeachingTurn(pending.kind, pending.version, offer if carry else pending.value, offer)

    def _ask(self, snapshot, text, temporary=None, *, clarified=False):
        if isinstance(temporary, Offer):
            reply = super()._ask(snapshot, text, temporary.action, clarified=clarified)
            if reply["event"] == "language":
                # Feedback after seeing the result belongs to the original request.
                self._remember_turn(snapshot, temporary)
            return self._annotate(reply, temporary)
        return super()._ask(snapshot, text, temporary, clarified=clarified)

    def _progress(self, snapshot, text, kind, *, named=None):
        if isinstance(kind, Offer):
            reply = super()._progress(snapshot, text, kind.action, named=named)
            if reply.get("decision", {}).get("action") == kind.action:
                self._remember_turn(snapshot, kind)
            return self._annotate(reply, kind)
        return super()._progress(snapshot, text, kind, named=named)

    def _annotate(self, reply, offer):
        result = reply.get("decision")
        p = offer.prediction
        if result is not None and p:
            influential = [(n, delta) for n, delta in p.effects[:3] if abs(delta) > 1e-9]
            result["meaning"] = {"action": p.action, "reason": p.reason, "scores": p.scores,
                                 "margin": p.margin, "direct": p.direct, "events": list(p.evidence),
                                 "demonstration": p.demonstration,
                                 "min_score": p.cutoff, "min_margin": MIN_MARGIN,
                                 "strongest_effects": [{"event": n, "margin_drop": d} for n, d in influential],
                                 "encoder": self.encoder.signature}
            ids = [n for n, _ in influential] if p.effects else list(p.evidence)
            if p.demonstration is not None:
                ids.append(p.demonstration)
            result["evidence"] = list(dict.fromkeys([*result["evidence"], *ids]))
        return reply

    def _apply(self, snapshot, offer):
        """Only these four local actions are available, never arbitrary command replay."""
        action = offer.action
        self.pending = None
        if action in ("status", "next"):
            reply = self._progress(snapshot, offer.text, action)
        elif action in ("brief", "detail"):
            self.pending = Pending("temporary", snapshot.version, action)
            reply = _reply("temporary", f"仅下一次回答用{ACTIONS[action]}模式。",
                           decision=self._decision(snapshot, Selection(action, "one_turn"), "pending"))
        else:
            raise ValueError("没有可采用的本地候选。")
        self._remember_turn(snapshot, offer)
        return self._annotate(reply, offer)

    def _interpret(self, snapshot, text):
        p = self._learner(snapshot).predict(text)
        offer = Offer(text, p.action, p)
        if p.direct:
            return self._apply(snapshot, offer)
        self.pending = None
        self._remember_turn(snapshot, offer, proposed=bool(p.action))
        if p.action:
            message = f"你是想选「{ACTIONS[p.action]}」吗？用 /采用 仅用一次。"
        elif p.reason == "conflict":
            message = "相关反馈冲突，暂不选择。请核对同义关系或更正反馈。"
        elif p.reason == "other":
            message = "这句话可能与已学做法无关，未采用。"
        else:
            message = "暂时不能确定你的意思。"
        if not self.store.read_only:
            message += ("用 /反馈 对 记住这次选择，或用 /反馈 加正确选项。" if p.action else
                        "用 /反馈 加进度、下一步、简短、详细或无关来教我。")
        choice = Selection(p.action or "unknown", "meaning")
        reply = _reply("proposal" if p.action else "uncertain", message,
                       decision=self._decision(snapshot, choice, "pending" if p.action else "abstained"))
        return self._annotate(reply, offer)

    def _explain(self, snapshot, verify):
        reply = super()._explain(snapshot, verify)
        relation = reply.get("decision", {}).get("relation")
        if relation:
            lines = [f"仅用 {relation['pairs']} 对有效表达调整相似度，未使用行为标签打分。"]
            for change in relation["without"]:
                lines.append(f"去掉 #{change['event']} 重学，相似度会变成 {change['score']:.3f}。")
            reply["message"] = "\n".join([*lines, reply["message"]])
        meaning = reply.get("decision", {}).get("meaning")
        if meaning:
            if meaning["demonstration"] is not None:
                prefix = f"这句表达有明确反馈 #{meaning['demonstration']}。"
            elif meaning["action"]:
                prefix = "这次候选来自相似表达。"
            else:
                prefix = "没有采用任何行为。"
            if meaning["reason"] == "disagreement":
                prefix += "首选与原反馈不符。"
            elif meaning["reason"] == "conflict":
                prefix += "相关反馈冲突。"
            if meaning["scores"]:
                first, second = sorted(meaning["scores"], key=meaning["scores"].get, reverse=True)[:2]
                prefix += f"「{ACTIONS[first]}」比「{ACTIONS[second]}」高 {meaning['margin']:.3f}，分数不代表概率。"
                prefix += (f"\n首选得分 {meaning['scores'][first]:.3f}，至少要达到 {meaning['min_score']:.3f}，"
                           f"并领先 {meaning['min_margin']:.3f}。")
                for effect in meaning["strongest_effects"]:
                    delta = effect["margin_drop"]
                    prefix += f"\n去掉 #{effect['event']} 重学，两者分差会变成 {meaning['margin'] - delta:.3f}。"
            reply["message"] = prefix + "\n" + reply["message"]
        return reply

    def _turn(self, snapshot, raw, pending, original):
        command, *args = raw.split(maxsplit=1)
        body = args[0] if args else ""
        prior = pending.offer if isinstance(pending, TeachingTurn) else None
        if command == "/关联":
            terms = body.replace("｜", "|").split("|")
            if len(terms) != 2 or not all(t.strip() for t in terms):
                return _reply("help", "请用 /关联 第一句｜第二句。")
            scores = self._learner(snapshot).compare(*terms)
            evidence = tuple(row["event"] for row in scores["without"])
            result = self._decision(snapshot, Selection("compare", "meaning", evidence), "local")
            result["relation"] = scores
            message = (f"相似度从 {scores['before']:.3f} 变为 {scores['after']:.3f}。" if scores["pairs"] else
                       f"原始相似度 {scores['before']:.3f}，尚无有效关系。")
            return _reply("comparison", message + "仅供比较，未选择行为。", decision=result)
        if command == "/理解":
            return self._interpret(snapshot, body)
        if command == "/采用":
            if body or not prior or pending.kind != "proposal":
                return _reply("help", "没有待采用的候选。")
            return self._apply(snapshot, prior)
        if command in ("/反馈", "/同义", "/忘表达"):
            if not body:
                return _reply("help", "请在命令后写出反馈或表达。")
            if self.store.read_only:
                return _reply("help", "这个主体只读，未保存反馈。")
            changes = feedback(snapshot.profile, command, body, prior)
            if not changes:
                return _reply("unchanged", "没有需要更新的表达。")
            now = int(self.clock() * 1_000_000)
            reply = self._save(snapshot, raw, now, now, None, changes=changes)
            self._reset_head()
            if reply["event"] == "learned":
                reply["message"] = "已记下同义关系。" if command == "/同义" else "已学习这句表达。"
            return reply

        reply = super()._turn(snapshot, raw, pending, original)
        if reply is None:
            return None
        if reply.get("after"):
            self._reset_head()
        if raw.startswith("/") or reply["event"] not in ("ignored", "private", "progress", "temporary", "language"):
            return reply
        if reply["event"] == "language" or (pending and pending.kind == "project" and reply["event"] == "progress"):
            return reply
        try:
            term = expression(raw)
        except ValueError:
            return reply
        if reply["event"] in ("ignored", "private"):
            return self._interpret(snapshot, raw)
        # An existing read or one-turn choice can become a demonstration only on explicit feedback.
        action = self.pending.value if reply["event"] == "temporary" else reply["decision"]["action"]
        if action in ACTIONS:
            learner = self._learner(snapshot)
            if term in learner.confirmed or term in learner.conflicts:
                return self._interpret(snapshot, raw)
            self._remember_turn(snapshot, Offer(raw, action))
        return reply
