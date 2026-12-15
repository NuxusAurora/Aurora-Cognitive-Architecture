"""Factorized heteroassociative fast weights and source-grounded recall."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
import time

import torch
from torch.nn import functional as F

from .domain import Question, current_support, parse_claim, parse_question, training_cues, unit
from .episodic import EpisodeEncoder
from .fast_weights import FAST_METHODS, MIN_ACTIVATION, competitive_activation
from .personal import admit


@lru_cache(maxsize=1024)
def _address(event_id):
    # Non-orthogonal distributed value codes. Key matching alone cannot decode an episode.
    generator = torch.Generator().manual_seed(event_id)
    return F.normalize(torch.randn(256, generator=generator), dim=0)


def strength(row, now):
    days = max(0.0, now - row["last_use"]) / 86400
    hits = min(16, row["hits"])
    half_life = (2 + 28 * row["importance"]) * (1 + 0.10 * hits)
    encoded = 0.45 + 0.55 * row["importance"]
    return row["gain"] * encoded * (1 + 0.22 * math.log1p(hits)) * 2 ** (-days / half_life)


def read_weights(rows, query, now, method="hebb"):
    if method not in FAST_METHODS:
        raise ValueError(f"Unknown fast readout {method!r}")
    if not rows:
        return {}
    keys = torch.stack([torch.from_numpy(r["key"]) for r in rows])
    codes = torch.stack([_address(r["id"]) for r in rows])
    gains = torch.tensor([strength(r, now) for r in rows], dtype=torch.float32)
    # h = Wq, with W = sum_i gain_i * value_i outer key_i. Keep W in low-rank form.
    similarity = keys @ query
    if method == "competitive8":
        similarity = competitive_activation(similarity[:, None], gains).squeeze(1)
    activation = codes.T @ (gains * similarity)
    decoded = codes @ activation
    return {r["id"]: float(score) for r, score, gain in zip(rows, decoded, gains)
            if score > MIN_ACTIVATION and gain > MIN_ACTIVATION}


def encode_keys(encoder, observations):
    """Encode each (original text, parsed claim) identically on write and migration."""
    cues, spans = [], []
    for text, claim in observations:
        start = len(cues)
        cues.append(text)
        if claim is not None:
            cues.append(training_cues(claim.subject, claim.relation)[0])
        spans.append((start, len(cues)))
    vectors = encoder.encode(cues)
    return [F.normalize(vectors[start:end].mean(0), dim=0) for start, end in spans]


class Hippocampus:
    def __init__(self, backbone, ledger, clock=time.time):
        self.encoder = backbone
        self.ledger = ledger
        self.clock = clock

    def remember(self, text, *, source, origin="user", confidence=1.0, importance=0.8,
                 occurred=None, claim=None, request_id=None):
        if not text.strip() or not source.strip():
            raise ValueError("An observation needs text and a source")
        if isinstance(self.encoder, EpisodeEncoder):
            claim = admit(text, claim, origin)
        if origin not in {"user", "reviewed", "external", "inference", "simulation"}:
            raise ValueError(f"Unknown origin: {origin}")
        now = self.clock()
        supplied_time = None if occurred is None else float(occurred)
        occurred = now if supplied_time is None else supplied_time
        if not math.isfinite(occurred):
            raise ValueError("An observation time must be finite and cannot be in the future")
        unit(confidence, "confidence")
        unit(importance, "importance")
        receipt = None
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError("A write request ID cannot be empty")
            # Fingerprint original input, independent of server time, inferred fields and representation space.
            payload = [text, origin, float(confidence), float(importance), supplied_time, asdict(claim) if claim else None]
            digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                               separators=(",", ":")).encode()).hexdigest()
            receipt = request_id, digest
            previous = self.ledger.receipt(source, *receipt)
            if previous is not None:
                return previous
        if occurred > now:
            raise ValueError("An observation time must be finite and cannot be in the future")
        claim = parse_claim(text) if claim is None else claim
        key, = encode_keys(self.encoder, [(text, claim)])
        return self.ledger.add(text, claim, source, origin, occurred, now, confidence, importance, key, receipt=receipt)

    def _rank(self, cue, now):
        query = self.encoder.encode([cue])[0]
        return read_weights(self.ledger.factors(now), query, now, self.ledger.fast_method())

    def recall(self, cue, limit=5):
        if not cue.strip() or limit < 1:
            raise ValueError("Recall needs a cue and a positive limit")
        now = self.clock()
        with self.ledger.transaction():
            scores = self._rank(cue, now)
            ids = sorted(scores, key=scores.get, reverse=True)[:limit]
            self.ledger.reinforce(ids, now)
            return [{"kind": "experience", "activation": scores[i], **asdict(self.ledger.get(i))}
                    for i in ids]

    def _facts(self, question, cue, now, fallback=None, latest=False):
        scores = self._rank(cue, now)
        history = self.ledger.history(question.subject, question.relation)
        records = [e for e in history if e.occurred <= now]
        if latest:
            records = [e for e in records if e.trusted][-1:]
        independent = isinstance(self.encoder, EpisodeEncoder) and question.relation == "经历"
        facts = []
        for support in current_support(records, separate_experiences=independent).values():
            event = support[-1]
            c = event.claim
            active = [e for e in support if e.id in scores]
            learned = not active and fallback is not None
            activation = scores
            if learned:
                activation = {e.id: score for e in support if (score := fallback(e)) is not None}
                active = [e for e in support if e.id in activation]
            if not active or (question.target and c.value != question.target):
                continue
            prior = [] if independent else [e.id for e in records if e.trusted and e.claim.slot == c.slot
                     and (e.claim.value, e.claim.positive) != (c.value, c.positive)
                     and (e.occurred, e.id) < (event.occurred, event.id)]
            pending = [] if independent else [e.id for e in records if not e.trusted and e.claim and e.claim.slot == c.slot
                       and e.claim != c and (e.occurred, e.id) >= (event.occurred, event.id)]
            facts.append({"kind": "reported_fact", "subject": c.subject, "relation": c.relation,
                          "value": c.value, "positive": c.positive,
                          "confidence": active[-1].confidence, "sources": [e.id for e in active],
                          "supersedes": prior, "unverified_conflicts": pending,
                          "activation": max(activation[e.id] for e in active)})
            if learned:
                facts[-1].update(kind="learned", training_sources=facts[-1]["sources"])
        return sorted(facts, key=lambda f: f["activation"], reverse=True)

    def ask(self, text, question=None, *, fallback=None, latest=False):
        question = question or parse_question(text)
        if question is None:
            return {"kind": "experience_search", "experiences": self.recall(text)}
        now = self.clock()
        with self.ledger.transaction():
            direct = self._facts(question, text, now, fallback, latest)
            findings = list(direct)
            if question.association:
                findings = self._associate(direct, now)
            evidence = sorted({i for f in findings for field in ("sources", "supersedes", "unverified_conflicts")
                               for i in f.get(field, [])})
            self.ledger.reinforce([i for f in findings for i in f["sources"]], now)
            return {"kind": "answer" if findings else "unknown", "identity": self.ledger.identity,
                    "findings": findings,
                    "evidence": [asdict(self.ledger.get(i)) for i in evidence]}

    def _associate(self, direct, now):
        positive = [f for f in direct if f["positive"]]
        denied = {f["value"] for f in direct if not f["positive"]}
        # A stated category-like preference is direct evidence. A shared preference
        # alone supports co-interest, never an item -> category assertion.
        stated = [f for f in positive if f["value"].endswith("游戏")]
        findings = list(stated)
        for item in positive:
            if item not in stated:
                for genre in stated:
                    findings.append(self._inference(genre, item, "co_preference"))
            cue = training_cues(item["value"], "类别")[0]
            categories = self._facts(Question(item["value"], "类别"), cue, now)
            for category in categories:
                if category["positive"] and category["value"] not in denied:
                    findings.append(self._inference(category, item, "preference_and_membership"))
        return findings

    @staticmethod
    def _inference(conclusion, premise, rule):
        return {"kind": "inference", "value": conclusion["value"], "positive": True, "rule": rule,
                "confidence": round(0.8 * min(conclusion["confidence"], premise["confidence"]), 3),
                "sources": premise["sources"] + conclusion["sources"]}

    def weaken(self, event_id, factor):
        unit(factor, "factor")
        self.ledger.scale_gain(event_id, factor)
