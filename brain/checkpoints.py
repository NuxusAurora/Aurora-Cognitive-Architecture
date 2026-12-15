"""Immutable local readout versions and a transactional, compare-and-swap active pointer."""
from dataclasses import dataclass, field
import hashlib
import json
import time

import torch
from safetensors.torch import load as load_tensors, save as save_tensors

from .binding import BindingReadout
from .content import ContentNetwork
from .cortex import BINDING_RECIPES, Readout, passes_gate
from .persistence import ConcurrentUpdate, connect, pack, unpack, writing


@dataclass
class Snapshot:
    version: int | None
    generation: int
    head: Readout | BindingReadout | ContentNetwork
    lineage: dict
    recipe: str = "linear"
    slot_lineage: dict = field(default_factory=dict)
    update_mode: str = "full"
    material_version: int | None = None
    material_lineage: dict | None = None
    material_slots: dict | None = None

    @property
    def source_ids(self):
        return {i for ids in self.lineage.values() for i in ids}

    def sources_for(self, subject, relation, label):
        if subject is not None and self.slot_lineage:
            key = json.dumps((subject, relation, *label), ensure_ascii=False)
            current, trained = self.slot_lineage, self.material_slots
            scope = "learned_binding" if isinstance(self.head, BindingReadout) else "input_key"
        else:
            key = json.dumps(label, ensure_ascii=False)
            current, trained = self.lineage, self.material_lineage
            scope = "output_label"
        result = {"training_sources": (trained if trained is not None else current).get(key, []), "source_scope": scope}
        if trained is not None:
            result["support_sources"] = current.get(key, [])
        return result


def _digest(metadata, weight, bias):
    return hashlib.sha256(metadata.encode() + b"\0" + weight + bias).hexdigest()


def checked_version(db, version):
    row = db.execute("SELECT * FROM versions WHERE id=?", (version,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown checkpoint {version}")
    if _digest(row["metadata"], row["weight"], row["bias"]) != row["digest"]:
        raise ValueError(f"Checkpoint {version} failed checksum verification")
    return row


def validated_material(db, version, identity, signature):
    """Resolve an optional provenance-only edition to one immutable, accepted tensor version."""
    row = checked_version(db, version)
    meta = json.loads(row["metadata"])
    numeric, spec = row, meta
    if meta.get("format") == 3:
        target = meta["material_version"]
        if not isinstance(target, int) or not 0 < target < version:
            raise ValueError("Invalid numeric checkpoint reference")
        numeric = checked_version(db, target)
        spec = json.loads(numeric["metadata"])
        if (numeric["digest"] != meta["material_sha256"] or meta.get("recipe") != spec.get("recipe", "linear")
                or not meta.get("slot_lineage") or meta["slot_lineage"].keys() != spec.get("slot_lineage", {}).keys()
                or row["weight"] or row["bias"]):
            raise ValueError("Evidence edition does not match its numeric checkpoint")
    if not row["accepted"] or not numeric["accepted"] or spec.get("format") not in (1, 2, 4) or not passes_gate(spec["metrics"]):
        raise ValueError("A rejected candidate cannot be activated")
    for record in (meta, spec):
        if record["identity"] != identity or record["signature"] != signature:
            raise ValueError("Incompatible checkpoint metadata")
    return row, meta, numeric, spec


class Checkpoints:
    def __init__(self, path, encoder, identity=None, *, readonly=False):
        self.db = connect(path, readonly=readonly)
        self.encoder = encoder
        try:
            if not readonly:
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS pointer (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1), active INTEGER, generation INTEGER,
                        identity TEXT, signature TEXT);
                    CREATE TABLE IF NOT EXISTS versions (
                        id INTEGER PRIMARY KEY, accepted INTEGER, metadata TEXT, weight BLOB, bias BLOB,
                        digest TEXT);
                """)
                if identity is not None:
                    with writing(self.db):
                        self.db.execute("INSERT OR IGNORE INTO pointer VALUES (1,NULL,0,?,?)",
                                        (identity, encoder.signature))
            row = self.db.execute("SELECT * FROM pointer").fetchone()
            if row is None:
                raise ValueError("No initialized checkpoint store for this identity")
            if (identity is not None and identity != row["identity"]) or row["signature"] != encoder.signature:
                raise ValueError("Checkpoint identity or backbone signature differs")
            self.identity = row["identity"]
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def revision(self):
        return tuple(self.db.execute("SELECT active,generation FROM pointer").fetchone())

    def weight_bytes(self, version):
        """Serialized candidate payload, excluding metadata, SQLite pages and WAL."""
        row = checked_version(self.db, version)
        return len(row["weight"]) + len(row["bias"])

    def load(self):
        version, generation = self.revision()
        if version is None:
            return Snapshot(None, generation, Readout([], self.encoder.dim), {})
        _, edition, row, meta = validated_material(self.db, version, self.identity, self.encoder.signature)
        labels = [tuple(label) for label in meta.get("labels", ())]
        recipe = meta.get("recipe", "linear")
        if meta["format"] == 4 and recipe == "content":
            head = ContentNetwork()
            head.load_state_dict(load_tensors(row["weight"]), strict=True)
        elif meta["format"] == 2 and recipe in BINDING_RECIPES:
            head = BindingReadout(meta["subjects"], meta["relations"], labels, self.encoder.dim,
                                  mention=meta.get("subject_mentions", False),
                                  relation_mention=meta.get("relation_mentions", False), typed=recipe == "typed_binding")
            head.load_state_dict(load_tensors(row["weight"]), strict=True)
        elif meta["format"] == 1 and recipe in {"linear", "contrastive"}:
            head = Readout(labels, self.encoder.dim)
            with torch.no_grad():
                head.weight.copy_(torch.from_numpy(unpack(row["weight"])).reshape_as(head.weight))
                head.bias.copy_(torch.from_numpy(unpack(row["bias"])))
        else:
            raise ValueError("Unknown checkpoint format or replay recipe")
        overlay = edition["format"] == 3
        return Snapshot(version, generation, head, edition["lineage"], recipe, edition.get("slot_lineage", {}),
                        edition["metrics"].get("requested_update", "full"), row["id"],
                        meta["lineage"] if overlay else None, meta.get("slot_lineage", {}) if overlay else None)

    def publish(self, previous, candidate, lineage, metrics, *, slot_lineage=None):
        accepted = passes_gate(metrics)
        if isinstance(candidate, ContentNetwork):
            layout = {"format": 4, "recipe": "content"}
            weight, bias = save_tensors(candidate.state_dict()), b""
        elif isinstance(candidate, BindingReadout):
            layout = {"format": 2, "recipe": "typed_binding" if candidate.typed else "binding", "subjects": candidate.subjects,
                      "relations": candidate.relations, "subject_mentions": candidate.mention_gain is not None,
                      "relation_mentions": candidate.relation_mention_gain is not None}
            weight, bias = save_tensors(candidate.state_dict()), b""
        else:
            layout = {"format": 1, "recipe": "contrastive" if metrics.get("recipe") == "contrastive" else "linear"}
            weight, bias = pack(candidate.weight), pack(candidate.bias)
        if not isinstance(candidate, ContentNetwork):
            layout["labels"] = candidate.labels
        if slot_lineage:
            layout["slot_lineage"] = slot_lineage
        metadata = json.dumps({**layout, "parent": previous.version, "created": time.time(),
                               "identity": self.identity, "signature": self.encoder.signature,
                               "lineage": lineage, "metrics": metrics},
                              ensure_ascii=False, sort_keys=True, allow_nan=False)
        return self._append(previous, accepted, metadata, weight, bias)

    def publish_evidence(self, previous, lineage, slot_lineage):
        _, edition, numeric, _ = validated_material(self.db, previous.version, self.identity, self.encoder.signature)
        if not slot_lineage or edition.get("slot_lineage", {}).keys() != slot_lineage.keys():
            raise ValueError("An evidence edition cannot change learned values or polarity")
        metadata = json.dumps({"format": 3, "parent": previous.version, "created": time.time(),
                               "identity": self.identity, "signature": self.encoder.signature,
                               "material_version": numeric["id"], "material_sha256": numeric["digest"],
                               "recipe": previous.recipe, "lineage": lineage, "slot_lineage": slot_lineage,
                               "metrics": {"operation": "evidence_refresh", "training_performed": False,
                                           "requested_update": previous.update_mode, "weight_delta_l2": 0.0}},
                              ensure_ascii=False, sort_keys=True, allow_nan=False)
        return self._append(previous, True, metadata, b"", b"")

    def _append(self, previous, accepted, metadata, weight, bias):
        digest = _digest(metadata, weight, bias)
        with writing(self.db):
            if self.revision() != (previous.version, previous.generation):
                raise ConcurrentUpdate("Active checkpoint changed during training; retry consolidation")
            cursor = self.db.execute("INSERT INTO versions(accepted,metadata,weight,bias,digest) VALUES(?,?,?,?,?)",
                                     (accepted, metadata, weight, bias, digest))
            version = cursor.lastrowid
            if accepted:
                self.db.execute("UPDATE pointer SET active=?,generation=generation+1", (version,))
        return version

    def rollback(self, version):
        with writing(self.db):
            validated_material(self.db, version, self.identity, self.encoder.signature)
            self.db.execute("UPDATE pointer SET active=?,generation=generation+1", (version,))

    def versions(self):
        active = self.db.execute("SELECT active FROM pointer").fetchone()[0]
        return [{"version": row["id"], "active": row["id"] == active,
                 "accepted": bool(row["accepted"]), "sha256": row["digest"],
                 **json.loads(row["metadata"])}
                for row in self.db.execute("SELECT id,accepted,digest,metadata FROM versions ORDER BY id")]
