"""A gradient-trained local subject × relation × signed-value tensor."""
import torch
from torch import nn
from torch.nn import functional as F
from .domain import parse_question
from .intent import relation_keys, subject_key


class BindingReadout(nn.Module):
    threshold = 0.60
    route_threshold = 0.55

    def __init__(self, subjects, relations, labels, dim, *, mention=False, relation_mention=False, typed=False):
        super().__init__()
        self.subjects, self.relations, self.labels = tuple(subjects), tuple(relations), tuple(labels)
        self.typed = typed
        # The last row of each readout denotes an unknown key.
        self.subject_router = nn.Linear(dim, len(subjects) + 1)
        self.relation_router = nn.Linear(dim, len(relations) + 1)
        self.mention_gain = nn.Parameter(torch.zeros(())) if mention else None
        self.relation_mention_gain = nn.Parameter(torch.zeros(())) if relation_mention else None
        with torch.no_grad():
            for router in (self.subject_router, self.relation_router):
                router.weight.zero_()
                router.bias.zero_()
        self.bindings = nn.Parameter(torch.full((len(subjects), len(relations), len(labels)), -3.0))

    @torch.no_grad()
    def extend(self, subjects, relations, labels):
        result = BindingReadout(sorted(set(subjects) | set(self.subjects)),
                                sorted(set(relations) | set(self.relations)),
                                sorted(set(labels) | set(self.labels)), self.subject_router.in_features,
                                mention=self.mention_gain is not None,
                                relation_mention=self.relation_mention_gain is not None, typed=self.typed)
        if self.mention_gain is not None:
            result.mention_gain.copy_(self.mention_gain)
        if self.relation_mention_gain is not None:
            result.relation_mention_gain.copy_(self.relation_mention_gain)
        for vocab, dest_vocab, router, dest in (
            (self.subjects, result.subjects, self.subject_router, result.subject_router),
            (self.relations, result.relations, self.relation_router, result.relation_router),
        ):
            for i, j in enumerate([dest_vocab.index(key) for key in vocab] + [len(dest_vocab)]):
                dest.weight[j].copy_(router.weight[i])
                dest.bias[j].copy_(router.bias[i])
        label_map = [result.labels.index(label) for label in self.labels]
        for s, subject in enumerate(self.subjects):
            for r, relation in enumerate(self.relations):
                result.bindings[result.subjects.index(subject), result.relations.index(relation),
                                label_map] = self.bindings[s, r]
        return result

    @torch.no_grad()
    def classify(self, features, *, texts=None):
        return [labels for _, _, labels in self.classify_routed(features, texts=texts)]

    def mentions(self, texts):
        if self.mention_gain is None or texts is None:
            return None
        rows = []
        for text in texts:
            names = {s for s in self.subjects if s in text}
            if not names and "用户" in self.subjects:
                parsed = parse_question(text)
                if parsed and parsed.subject == "用户":
                    names.add("用户")
            longest = {s for s in names if not any(s != other and s in other for other in names)}
            rows.append([float(s in longest) for s in self.subjects] + [float(not names)])
        return torch.tensor(rows, dtype=torch.float32).reshape(len(rows), len(self.subjects) + 1)

    def subject_logits(self, features, mentions):
        logits = self.subject_router(features)
        return logits if mentions is None else logits + self.mention_gain * mentions

    @torch.no_grad()
    def reset_routes(self):
        for router in (self.subject_router, self.relation_router):
            router.weight.zero_()
            router.bias.zero_()
        for gain in (self.mention_gain, self.relation_mention_gain):
            if gain is not None:
                gain.zero_()

    def relation_mentions(self, texts):
        if self.relation_mention_gain is None or texts is None:
            return None
        rows = [[float(r in text) for r in self.relations] + [0.] for text in texts]
        return torch.tensor(rows, dtype=torch.float32).reshape(len(rows), len(self.relations) + 1)

    def relation_logits(self, features, mentions):
        logits = self.relation_router(features)
        return logits if mentions is None else logits + self.relation_mention_gain * mentions

    @torch.no_grad()
    def by_key(self, subject, relation, confidence=1.0):
        if subject not in self.subjects or relation not in self.relations:
            return []
        scores = self.bindings[self.subjects.index(subject), self.relations.index(relation)].sigmoid()
        return [(self.labels[i], round(min(float(scores[i]), confidence), 5))
                for i in scores.argsort(descending=True).tolist() if scores[i] >= self.threshold]

    @torch.no_grad()
    def classify_routed(self, features, *, texts=None):
        s_prob, s_id = self.subject_logits(features, self.mentions(texts)).softmax(-1).max(-1)
        r_prob, r_id = self.relation_logits(features, self.relation_mentions(texts)).softmax(-1).max(-1)
        predictions = []
        for i, (s, r, confidence) in enumerate(zip(s_id.tolist(), r_id.tolist(),
                                                   torch.minimum(s_prob, r_prob).tolist())):
            if self.typed:
                if texts is None:
                    raise ValueError("Typed routing requires the current question text")
                named = subject_key(texts[i], self.subjects)
                fields = relation_keys(texts[i], self.relations)
                if named is None or len(fields) > 1:
                    predictions.append((None, None, []))
                    continue
                s = self.subjects.index(named)
                if fields:
                    r = self.relations.index(next(iter(fields)))
                    confidence = 1.0
                else:
                    confidence = float(r_prob[i])
                    if confidence < 0.75:
                        predictions.append((None, None, []))
                        continue
            if s == len(self.subjects) or r == len(self.relations) or confidence < self.route_threshold:
                predictions.append((None, None, []))
                continue
            subject, relation = self.subjects[s], self.relations[r]
            predictions.append((subject, relation, self.by_key(subject, relation, confidence)))
        return predictions


def value_targets(head, groups):
    ss = torch.tensor([head.subjects.index(g.subject) for g in groups])
    rr = torch.tensor([head.relations.index(g.relation) for g in groups])
    yy = torch.tensor([[float(label in g.answers) for label in head.labels] for g in groups])
    return ss, rr, yy


def fit_value_rows(head, groups, steps):
    """Optimize a compact copy of the changed cells, then install them in the candidate."""
    ss, rr, targets = value_targets(head, groups)
    patch = nn.Parameter(head.bindings[ss, rr].detach().clone())
    optimizer = torch.optim.Adam([patch], lr=0.10)
    losses = []
    for i in range(steps):
        loss = F.binary_cross_entropy_with_logits(patch, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in (0, steps - 1):
            losses.append(float(loss.detach()))
    with torch.no_grad():
        head.bindings[ss, rr] = patch
    return losses


def fit_binding(head, features, cues, groups, steps):
    subjects = {name: i for i, name in enumerate(head.subjects)}
    relations = {name: i for i, name in enumerate(head.relations)}
    s_target = torch.tensor([subjects.get(q.subject, len(subjects)) for q in cues])
    mentions = head.mentions([q.text for q in cues])
    relation_mentions = head.relation_mentions([q.text for q in cues])
    r_target = torch.tensor([relations.get(q.relation, len(relations)) for q in cues])
    ss, rr, yy = value_targets(head, groups)
    subject_params = list(head.subject_router.parameters())
    if head.mention_gain is not None:
        subject_params.append(head.mention_gain)
    relation_params = list(head.relation_router.parameters())
    if head.relation_mention_gain is not None:
        relation_params.append(head.relation_mention_gain)
    optimizer = torch.optim.Adam([
        {"params": subject_params, "lr": 0.045},
        {"params": relation_params, "lr": 0.045},
        {"params": [head.bindings], "lr": 0.10},
    ])
    losses = []
    for i in range(steps):
        loss = (F.cross_entropy(head.subject_logits(features, mentions), s_target)
                + F.cross_entropy(head.relation_logits(features, relation_mentions), r_target)
                + F.binary_cross_entropy_with_logits(head.bindings[ss, rr], yy))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in (0, steps - 1):
            losses.append(float(loss.detach()))
    return losses
