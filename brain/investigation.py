"""Offline acquisition from an explicitly reviewed, read-only source. One atomic lesson."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re

from .concept_paths import TOKEN
from .encounters import EVENTS
from .evidence import reference_origins
from .exploration import DEFAULT_BUDGET, find_inquiry, question, uncertainty_change, validate_budget
from .observations import reference_edit
from .profiles import expected_profile, profile_answer, profile_question, verified_sign, verify_goal


def _load_reference(path):
    from .experience_weights import snapshot_namespace
    if snapshot_namespace(path) == "dual":
        from .dual_weights import load_dual
        return load_dual(path)
    from .weights import load_weights
    return load_weights(path)


def _check(answer, issue):
    """A complete, direct single-cell measurement is the only admissible output."""
    reason = answer.get("reason")
    if answer["kind"] == "unknown":
        if reason in {"unknown_title", "unmeasured", "conflicting_observations"}:
            return reason
        raise ValueError("参考记忆无法可靠读出，已放弃本轮更新。")
    verified_sign(answer, issue.target, issue.feature)
    return reason


@dataclass(frozen=True)
class _Reference:
    path: Path
    source: str
    digest: str
    model: object

    def verify(self):
        if self.path.is_symlink() or sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise ValueError("参考记忆在求证期间有变化，未保存本轮结果。")


def _references(files, excluded):
    refs = []
    for path, label in files:
        digest = sha256(path.read_bytes()).hexdigest()
        if digest == excluded or any(ref.digest == digest for ref in refs):
            raise ValueError("参考权重须彼此独立，不能使用当前主权重或同一文件的副本。")
        ref = _Reference(path, label, digest, _load_reference(path))
        ref.verify()
        refs.append(ref)
    return refs


def _consult(refs, store, version, issue, row, result):
    """Neither a reused source nor a split vote can serve as independent confirmation."""
    if issue.basis.get("evidence"):
        origins, tracked = reference_origins(store.path, version, EVENTS, issue.basis["evidence"])
        row["origin_check"] = "local_record" if tracked else "unavailable"
        if any(ref.digest in origins for ref in refs):
            return "same_reference"
    outcome = _check(refs[0].model.answer(row["question"]), issue)
    if result.get("challenge"):
        result["readings"] += 1
    if len(refs) == 2 and outcome in {"observed", "checked_absent"}:
        other = _check(refs[1].model.answer(row["question"]), issue)
        result["readings"] += 1
        row.update(primary_outcome=outcome, witness_outcome=other)
        if other not in {"observed", "checked_absent"}:
            return "witness_unresolved"
        if other != outcome:
            return "source_disagreement"
    return outcome


def investigate(store, *, reviewed=None, target=None, goal=None, budget=DEFAULT_BUDGET,
                challenge=False, apply=False, witness=None, witness_source=None):
    """Choose before consulting the reference. Successive tests see only acquired signs."""
    validate_budget(budget)
    if apply and not (challenge and reviewed is not None):
        raise ValueError("--apply 仅用于指定 --reviewed 和 --source 的 --challenge。")
    files = [(Path(reviewed), store.source)] if reviewed is not None else []
    if witness is not None or witness_source is not None:
        if not (challenge and files and witness is not None and witness_source and witness_source.strip()):
            raise ValueError("交叉核对需要 --challenge、--reviewed、--source、--witness 和 --witness-source。")
        files.append((Path(witness), witness_source.strip()))
    if target is not None and not re.fullmatch(TOKEN, target):
        raise ValueError("--target 只接受一个不带书名号的对象名。")
    request = profile_question(goal) if goal is not None else None
    if goal is not None and (target is not None or not request or not request.features):
        raise ValueError("--question 只接受单独的属性问题，例如「《海岸》有联机、匹配吗？」。")
    model, version = store.snapshot()
    events = model.read(EVENTS) if model is not None else []
    if events is None:
        raise ValueError("经历无法可靠读出，已放弃本轮更新。")
    refs = []
    for path, _ in files:
        if (not path.is_file() or path.is_symlink() or path.resolve().is_relative_to(store.history.resolve())
                or (store.path.exists() and path.samefile(store.path))):
            raise ValueError("请指定独立、已审核的本地参考权重，不能引用当前记忆或其回滚目录。")
    steps, edits, attempted = [], [], set()
    result = {"before": version, "after": version, "budget": budget, "steps": steps, "acquired": 0}
    if challenge:
        result.update(challenge=True, apply=apply, corrected=0, readings=0)
    if request:
        answer = model.answer(goal) if model else profile_answer(request, {}, {}, route="weights")
        result["goal"] = {"question": goal, "before": answer["reason"], "result": answer}
        if not challenge and answer["kind"] == "answer":
            return {**result, "stop": "settled"}
        if answer["reason"] == "unknown_title":
            return {**result, "stop": "unknown_title"}
        if answer["reason"] not in {"observed", "checked_absent", "unmeasured", "conflicting_observations"}:
            raise ValueError("原问题无法可靠读出，暂不查证。")
        missing = set(answer.get("unmeasured", ()))
    for _ in range(budget):
        issue, stop = find_inquiry(model, focus=request.target if request else target or "",
                                   needed=request.features if request else (), attempted=attempted, events=events,
                                   challenge=challenge)
        if issue is None:
            break
        row = {**asdict(issue), "question": question(issue)}
        steps.append(row)
        if not files:
            stop = "preview"
            break
        if issue.kind not in {"distinguish", "corroborate", "gap", "challenge", "counterexample"}:
            stop = "requires_person"
            break
        if not refs:
            refs = _references(files, version if challenge else None)
            result.update(reference_sha256=refs[0].digest, source=store.source)
            if len(refs) == 2:
                result["witness"] = {"source": refs[1].source, "sha256": refs[1].digest}
        attempted.add(issue.key)
        outcome = _consult(refs, store, version, issue, row, result)
        row["outcome"] = outcome
        if outcome in {"observed", "checked_absent"}:
            positive = outcome == "observed"
            if challenge:
                from .falsification import assess
                row.update(assess(issue, positive))
                if not apply:
                    row["would"] = row.pop("action")
            else:
                row.update(uncertainty_change(issue, positive))
            edit = reference_edit(issue.target, issue.feature, positive, review=challenge)
            edits.append(edit)
            events.append((edit.value, edit.positive))
            if request and not challenge:
                missing.discard(issue.feature)
                if not positive or not missing:
                    stop = "settled"
                    break
        elif challenge:
            row["verdict"] = "unresolved"
    else:
        stop = "budget"
    result["stop"] = stop
    if challenge and request and edits:
        expected = expected_profile(request, events)
        result["goal"]["proposed"] = expected["reason"]
    if not edits or (challenge and not apply):
        if refs:
            for ref in refs:
                ref.verify()
            if store.snapshot()[1] != version:
                raise ValueError("查证期间当前记忆已变化，请重新核实。")
        return result

    def validate(candidate):
        if candidate.read(EVENTS) != events:
            raise ValueError("重载后经历与预期不同，已放弃本轮更新。")
        for item in steps:
            if item.get("outcome") in {"observed", "checked_absent"}:
                answer = candidate.answer(item["question"])
                verified_sign(answer, item["target"], item["feature"])
                if answer["reason"] != item["outcome"]:
                    raise ValueError("重载后复问不一致，已放弃本轮更新。")
                item["recheck"] = answer["reason"]
        if request:
            answer = candidate.answer(goal)
            if challenge:
                verify_goal(answer, expected)
            elif ((answer["kind"] == "answer") != (stop == "settled")
                  or answer["reason"] not in {"observed", "checked_absent", "unmeasured"}):
                raise ValueError("重载后原问题的结论与查证不一致，已放弃本轮更新。")
            result["goal"]["result"] = answer
        for ref in refs:
            ref.verify()

    entry = store.update(edits, expected=version, reference_sha256=refs[0].digest,
                         witness=result.get("witness"), validate=validate)
    result.update(acquired=len(edits), after=entry["after"], format=entry["format"])
    if challenge:
        result["corrected"] = sum(row.get("action") == "corrected" for row in steps)
    return result
