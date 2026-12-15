"""Composition root. Event storage and the parameter-only reader have independent lifetimes."""
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
import time

from .checkpoints import Checkpoints
from .content import ContentNetwork
from .cortex import semantic_answer, transfer
from .domain import current_support, parse_question, training_cues
from .episodic import EpisodeEncoder
from .hippocampus import Hippocampus
from .ledger import Ledger
from .personal import personal_question


@contextmanager
def open_brain(directory, encoder, clock=time.time):
    directory = Path(directory)
    if (directory / "cortex.sqlite3").exists() and not (directory / "episodes.sqlite3").exists():
        raise ValueError("Episode ledger missing for this identity. The semantic command can read its weights.")
    with ExitStack() as resources:
        ledger = resources.enter_context(closing(Ledger(directory / "episodes.sqlite3", encoder.signature)))
        versions = resources.enter_context(closing(Checkpoints(directory / "cortex.sqlite3", encoder,
                                                               ledger.identity)))
        yield Hippocampus(encoder, ledger, clock), versions


def parameter_answer(encoder, store, question, then=None, *, key=None):
    snapshot = store.load()
    if isinstance(encoder, EpisodeEncoder):
        if not isinstance(snapshot.head, ContentNetwork):
            raise ValueError("当前版本没有内容权重，请先运行 --memory-only consolidate。")
        if then:
            raise ValueError("纯记忆不执行知识推理。")
        return {**snapshot.head.answer(question, key=key), "checkpoint": snapshot.version,
                "identity": store.identity, "recipe": snapshot.recipe}
    if then:
        findings = transfer(encoder, snapshot.head, question, then, snapshot.sources_for, key=key)
    else:
        findings = semantic_answer(encoder, snapshot.head, question, snapshot.sources_for, key=key)
        for f in findings:
            f["kind"] = "learned"
    return {"kind": "answer" if findings else "unknown", "route": "cortex",
            "identity": store.identity, "checkpoint": snapshot.version, "recipe": snapshot.recipe, "findings": findings}


def _learned_score(snapshot, encoder, question, cue):
    """Match a current observation to either a decoded answer or a legacy address."""
    if snapshot.version is None:
        return None
    if isinstance(snapshot.head, ContentNetwork):
        decoded, score = snapshot.head.decode((question.subject, question.relation))
        values, sources = set(decoded or ()), snapshot.source_ids

        def match(event):
            if event.id in sources and (event.claim.value, event.claim.positive) in values:
                return score
            return None

        return match
    predicted = snapshot.head.classify(encoder.encode([cue]))[0]
    scores = {address: score for (address, _), score in predicted}
    return lambda event: scores.get(event.id)


def episode_answer(fast, store, text, key=None):
    question = personal_question(text)
    if question is None or (key and (key.subject, key.relation) != (question.subject, question.relation)):
        return {"kind": "unknown", "route": "intent", "identity": fast.ledger.identity, "findings": []}
    cue = training_cues(question.subject, question.relation)[0]
    snapshot = store.load()
    fallback = _learned_score(snapshot, fast.encoder, question, cue)
    # Audited queries still reconcile learned values with newer corrections.
    latest = question.relation == "经历" and ("上次" in text or "最近" in text)
    result = fast.ask(cue, question, fallback=fallback, latest=latest)
    kinds = {item["kind"] for item in result["findings"]}
    if "learned" not in kinds:
        return {**result, "route": "fast"}
    route = "mixed" if "reported_fact" in kinds else "cortex"
    return {**result, "route": route, "checkpoint": snapshot.version}


def ask(encoder, fast, store, text, question=None):
    """Use current experience first, then learned answers with still-current sources."""
    if isinstance(encoder, EpisodeEncoder):
        return episode_answer(fast, store, text, question)
    question = question or parse_question(text)
    if question is not None:
        immediate = fast.ask(text, question)
        if immediate["findings"] or question.association:
            return {**immediate, "route": "fast"}
    learned = parameter_answer(encoder, store, text, key=question)
    supported = []
    current_ids = {}
    now = fast.clock()
    for finding in learned["findings"]:
        valid = []
        source_field = "support_sources" if "support_sources" in finding else "training_sources"
        for event_id in finding[source_field]:
            event = fast.ledger.get(event_id)
            claim = event.claim
            if question and ((claim.subject, claim.relation) != (question.subject, question.relation)
                             or (question.target and claim.value != question.target)):
                continue
            pair = (claim.subject, claim.relation)
            if pair not in current_ids:
                history = (e for e in fast.ledger.history(*pair) if e.occurred <= now)
                current_ids[pair] = {e.id for group in current_support(history).values() for e in group}
            if event_id in current_ids[pair]:
                valid.append(event_id)
        # A free-form question has no reliable subject filter; withhold an ambiguous
        # output when some of its contributing assertions have since been revised.
        if valid and (question or len(valid) == len(finding[source_field])):
            if valid != finding[source_field]:
                finding = {**finding, "support_sources": valid}
            supported.append(finding)
    if supported:
        return {**learned, "findings": supported}
    if question is not None:
        return {**immediate, "route": "fast"}
    return {"kind": "experience_search", "route": "fast", "experiences": fast.recall(text)}
