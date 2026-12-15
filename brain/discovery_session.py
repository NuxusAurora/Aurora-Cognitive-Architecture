"""Offline, opt-in observation of a single user-initiated repair after an abstention."""
from dataclasses import dataclass, replace
import re

from .dialogue import private_cue
from .discovery import MIN_CONTEXT, Discoveries, Objection, Suggestion
from .domain import clean
from .interaction import Trial, agree
from .meaning_feedback import Offer, feedback
from .meaning_session import MeaningSession, TeachingTurn
from .meaning_signal import ACTIONS, expression
from .personal_session import _reply
from .progress import progress_terms
from .repair import DAY, Repair
from .response_style import Selection
from .service_habits import habit_reply


LIFETIME = 120_000_000
# Exclusions for passive collection only. No word here predicts any action.
_EXCLUDE = re.compile(r"不|别|拒绝|取消|勿|禁止|停止|并非|没让|先用|他|她|有人|对方|引用|"
                      r"假如|如果|假设|模拟|比如|例如|据说|听说|也许|可能|或者|是否|"
                      r"\b(?:no|not|don t|never|if|maybe|example)\b", re.I)


@dataclass(frozen=True)
class Inquiry(TeachingTurn):
    asked: int
    forecast: Trial | None = None


def _cue(snapshot, raw):
    try:
        term = expression(raw)
    except ValueError:
        return ""
    if (not re.fullmatch(r"[a-z\u4e00-\u9fff ]{2,48}", term) or _EXCLUDE.search(term)
            or habit_reply(term) is not None
            or private_cue(snapshot.model, term, private_terms=progress_terms(snapshot.profile))):
        return ""
    return term


def _outcome(raw, reply):
    """Read only explicit, successful local choices, never a learned or generated answer."""
    if not reply or reply.get("after") or "meaning" in reply.get("decision", {}):
        return None
    if raw.startswith("/") and raw.split(maxsplit=1)[0] not in ("/进度", "/下一步"):
        return None
    if _EXCLUDE.search(raw) or re.search(r"""[「」『』“”‘’"'《》\n]""", raw):
        return None
    if reply["event"] == "progress":
        decision = reply["decision"]
        if decision["reason"] == "progress" and decision["action"] in ("next", "status"):
            return decision["action"]
    return None


class DiscoverySession(MeaningSession):
    def _reset_head(self):
        super()._reset_head()
        self._observed = self._epoch = None

    def start(self):
        return {**super().start(), "discover": True, "observing": not self.store.read_only}

    def _remember_turn(self, snapshot, offer, *, proposed=False):
        super()._remember_turn(snapshot, offer, proposed=proposed)
        if isinstance(offer, Suggestion):
            # Keep feedback tied to the actual result, including a deferred
            # project selection or a one-turn answer. Adoption never trains.
            pending = self.pending
            self.pending = Inquiry(pending.kind, pending.version, pending.value, offer, int(self.clock() * 1_000_000))

    def _discoveries(self, snapshot, now, *, resolved=False):
        if any(row.recorded > now for row in snapshot.profile.select("repair")):
            raise ValueError("互动时间在当前时刻之后，已暂停联想。")
        key = (snapshot.version, now // DAY)
        if key != self._epoch:
            self._observed = {}
            self._epoch = key
        if resolved not in self._observed:
            self._observed[resolved] = Discoveries(self.encoder, snapshot.profile, key[1],
                                                   self._learner(snapshot), resolved=resolved)
        return self._observed[resolved]

    def _annotate(self, reply, offer):
        result = super()._annotate(reply, offer)
        if isinstance(offer, Suggestion) and "decision" in result:
            decision = result["decision"]
            decision["discovery"] = {"days": offer.days, "events": list(offer.sources),
                                     "basis": "response" if offer.resolved else "attempt",
                                     "corroborated_by": offer.corroborated_by,
                                     "hit_days": offer.balance[0], "miss_days": offer.balance[1]}
            decision["evidence"] = sorted(set(decision["evidence"]).union(offer.sources))
        return result

    def _consider(self, snapshot, raw, reply, now):
        term = _cue(snapshot, raw)
        if not term:
            return reply
        observed = self._discoveries(snapshot, now)
        responses = self._discoveries(snapshot, now, resolved=True)
        if term in observed.checked.conflicts or term in responses.checked.conflicts:
            self.pending = None
            return _reply("uncertain", "这句话有冲突或曾被拒绝，已暂停联想。",
                          decision=self._decision(snapshot, Selection("unknown", "rephrase"), "abstained"))
        if reply["event"] == "proposal":
            return reply
        forecast = observed.forecast(term)
        offer = observed.suggest(term)
        alternative = responses.suggest(term)
        if isinstance(alternative, Objection):
            offer = alternative
        elif not isinstance(offer, Objection) and (offer or alternative):
            other = responses.forecast(term)
            action = agree(offer and offer.action, alternative and alternative.action,
                           forecast and forecast.outcome, other and other.outcome)
            offer = (offer or alternative) if action else None
        if isinstance(offer, Objection):
            self.pending = None
            evidence = tuple(sorted({offer.event, offer.reference, offer.current}))
            decision = self._decision(snapshot, Selection("unknown", "objection", evidence), "abstained")
            decision["objection"] = {"event": offer.event, "reference": offer.reference,
                                     "current": offer.current, "score": offer.score, "cutoff": MIN_CONTEXT}
            return _reply("uncertain", "你纠正过类似的理解，这次先不选。", decision=decision)
        if offer:
            self.pending = Inquiry("proposal", snapshot.version, None, offer, now)
            message = f"根据之前的改口，你想选「{ACTIONS[offer.action]}」吗？用 /采用 仅用一次。"
            if not self.store.read_only:
                message += "「确认」采用并记住这句。「拒绝」停用这句。「不对」还会纠正相似误判。"
            decision = self._decision(snapshot, Selection(offer.action, "discovery"), "pending")
            return self._annotate(_reply("proposal", message, decision=decision), offer)
        if self.store.read_only:
            return reply
        self.pending = Inquiry("probe", snapshot.version, None, Offer(term, None), now, forecast)
        decision = self._decision(snapshot, Selection("unknown", "rephrase"), "abstained")
        return _reply("uncertain", "暂时没听懂。请换个说法，或用 /取消 跳过这次观察。", decision=decision)

    def _observe(self, snapshot, pending, raw, reply, now, response, anticipated):
        action = _outcome(raw, reply)
        if (reply and reply["event"] == "temporary" and isinstance(self.pending, TeachingTurn)
                and not self.pending.offer.prediction and not _EXCLUDE.search(raw)):
            action = self.pending.offer.action
        if not action:
            return reply
        prior = pending.forecast
        event = Repair(pending.offer.text, action, self.encoder.signature, prior.number if prior else None,
                       response, anticipated.number if anticipated else None)
        change = event.change(snapshot.profile.identity)
        for row in snapshot.profile.select("repair"):
            if row.recorded // DAY == now // DAY and row.value:
                previous = Repair.read(snapshot.profile.identity, row)
                if (previous.text, previous.action, previous.encoder) == (event.text, action, event.encoder):
                    return reply
        entry = self.store.submit(snapshot, raw, now, changes=(change,), occurred=now)
        self._reset_head()
        after = entry["after"]
        if self.pending:
            self.pending = replace(self.pending, version=after)
        if "decision" not in reply:
            reply["decision"] = self._decision(snapshot, Selection(action, "one_turn"), "pending")
        decision = reply["decision"]
        decision["version"] = after
        check = {"event": entry["events"][0], "outcome": action, "prior": event.parent,
                 "response_saved": bool(response), "response_prior": event.response_parent,
                 "response_matched": anticipated.outcome == action if anticipated else None,
                 "matched": prior.outcome == action if prior else None}
        decision["observation"] = check
        decision["evidence"].extend((*change.evidence, check["event"]))
        reply.update(interaction=check, after=after, before=snapshot.version)
        reply["message"] += "\n已记录这次改口线索，未确认同义。"
        return reply

    def _resolve(self, snapshot, pending, raw, now):
        if self.store.read_only:
            return _reply("help", "当前只读，可用 /采用 仅用一次。")
        if raw not in ("确认", "拒绝", "不对"):
            return _reply("help", "没有更改记忆。要作决定，请重新提问后直接输入「确认」「拒绝」或「不对」。")
        if raw != "确认":
            stop = raw == "拒绝"
            parent = None if stop else pending.offer.reference
            repair = Repair(pending.offer.text, "reject" if stop else "mistake", self.encoder.signature,
                            None if pending.offer.resolved else parent,
                            response_parent=parent if pending.offer.resolved else None)
            change = repair.change(snapshot.profile.identity)
            saved = self._save(snapshot, raw, now, now, None, changes=(change,))
            self._reset_head()
            saved["message"] = "已停止这句联想。" if stop else "已记录反例，暂停这句及类似的提议。"
            return saved
        changes = feedback(snapshot.profile, "/反馈", "对", pending.offer)
        entry = self.store.submit(snapshot, raw, now, changes=changes, occurred=now)
        self._reset_head()
        current = self.store.view()
        if current.version != entry["after"]:
            raise ValueError("记忆又有变化，未采用上次的选择。")
        reply = self._interpret(current, pending.offer.text)
        self.store.verify(current)
        reply.update(before=snapshot.version, after=current.version)
        reply["message"] = "已记住这句表达。\n" + reply["message"]
        return reply

    def _compare(self, snapshot, raw, reply, now):
        observed = self._discoveries(snapshot, now)
        if not observed.readout:
            return reply
        terms = raw.split(maxsplit=1)[1].replace("｜", "|").split("|")
        if any(expression(t) in observed.checked.conflicts for t in terms):
            return reply
        relation = observed.readout.compare(*terms)
        decision = reply["decision"]
        decision["discovered_relation"] = relation
        evidence = [r.number for g in observed.checked.groups for r in g]
        decision["evidence"] = sorted(set(decision["evidence"]).union(evidence))
        reply["message"] += f"\n另用 {relation['pairs']} 对改口关系计算，相似度为 {relation['after']:.3f}。"
        return reply

    def _explain(self, snapshot, verify):
        reply = super()._explain(snapshot, verify)
        decision = reply.get("decision", {})
        if "objection" in decision:
            detail = decision["objection"]
            note = (f"扣除原表达后，与反例 #{detail['event']} 的相似度为 {detail['score']:.3f}，"
                    f"达到暂停提议的门槛 {detail['cutoff']:.3f}。")
            reply["message"] = note + "\n" + reply["message"]
        if "discovery" in decision:
            basis = decision["discovery"]
            role = "改口后的说法" if basis["basis"] == "response" else "最初没听懂的说法"
            detail = (f"核对{role}。近 30 天里有 {basis['days']} 天改口后做出了相同选择。"
                      f"事先预测命中 {basis['hit_days']} 天，未命中 {basis['miss_days']} 天。关联仍需本人确认。")
            if basis["corroborated_by"]:
                detail += f"把其他选择也纳入比较后仍支持这一项，主要依据是 #{basis['corroborated_by']}。"
            reply["message"] = detail + "\n" + reply["message"]
        if "observation" in decision:
            matched = decision["observation"]["matched"]
            detail = {True: "与先前预测一致", False: "推翻了这次预测", None: "没有可核对的预测"}[matched]
            reply["message"] = "本次选择" + detail + "，仅作线索。\n" + reply["message"]
        if "discovered_relation" in decision:
            info = decision["discovered_relation"]
            reply["message"] += f"\n另有 {info['pairs']} 对改口形成的关系，分开计算。"
        return reply

    def _turn(self, snapshot, raw, pending, original):
        now = int(self.clock() * 1_000_000)
        if isinstance(pending, Inquiry):
            if not (0 <= now - pending.asked <= LIFETIME and now // DAY == pending.asked // DAY):
                pending = None
                if clean(raw) in ("确认", "拒绝", "不对", "/采用", "/反馈 对"):
                    return _reply("help", "上次询问已过期。")
            elif (pending.kind == "proposal" and clean(raw) == "确认"
                  or isinstance(pending.offer, Suggestion) and clean(raw) in ("拒绝", "不对")):
                return self._resolve(snapshot, pending, raw, now)
        testing = isinstance(pending, Inquiry) and pending.kind == "probe"
        if testing:
            # Freeze the second prediction before the ordinary parser reveals
            # whether this is even a supported user-initiated choice.
            response = _cue(snapshot, raw)
            if response == pending.offer.text:
                response = ""
            controls = self._discoveries(snapshot, now, resolved=True)
            anticipated = controls.forecast(response) if response else None
        reply = super()._turn(snapshot, raw, pending, original)
        if not reply:
            return reply
        if testing:
            reply = self._observe(snapshot, pending, raw, reply, now, response, anticipated)
        if reply["event"] == "comparison":
            return self._compare(snapshot, raw, reply, now)
        if (not raw.startswith("/") and reply["event"] in ("uncertain", "proposal")
                and reply["decision"]["meaning"]["reason"] in ("no_feedback", "uncertain", "candidate")
                and reply["decision"]["meaning"]["demonstration"] is None):
            return self._consider(snapshot, raw, reply, now)
        return reply
