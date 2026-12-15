"""Move a consistent ACA identity into a new frozen representation space."""
from contextlib import ExitStack, closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from .checkpoints import Checkpoints, validated_material
from .consolidation import binding_lineage, replay_groups, training_lineage
from .cortex import RECIPES, fit, passes_gate
from .hippocampus import encode_keys
from .ledger import Ledger
from .persistence import ConcurrentUpdate, writing


@dataclass
class SourceState:
    identity: str
    signature: str
    active: int | None
    generation: int
    digest: str | None
    material_version: int | None
    material_digest: str | None
    recipe: str
    fast_method: str
    update_mode: str
    lineage: dict
    evidence: dict | None
    evidence_slots: dict | None
    observations: list
    receipts: list


def _existing(path):
    # mode=rw allows a short writer lock without creating or initializing a database.
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=30)
    db.row_factory = sqlite3.Row
    return db


def _data_versions(databases):
    return tuple(db.execute("PRAGMA data_version").fetchone()[0] for db in databases)


def _capture(episodes, cortex):
    identity = episodes.execute("SELECT uuid,signature FROM identity WHERE singleton=1").fetchone()
    pointer = cortex.execute("SELECT * FROM pointer WHERE singleton=1").fetchone()
    if not identity or not pointer or (identity["uuid"], identity["signature"]) != (
            pointer["identity"], pointer["signature"]):
        raise ValueError("Source databases belong to different identities or representation spaces")
    active = pointer["active"]
    digest, recipe, lineage, update_mode = None, "linear", {}, "full"
    evidence = evidence_slots = material_version = material_digest = None
    if active is not None:
        row, edition, numeric, meta = validated_material(cortex, active, identity["uuid"], identity["signature"])
        material_version, material_digest = numeric["id"], numeric["digest"]
        digest, recipe, lineage = row["digest"], meta.get("recipe", "linear"), meta["lineage"]
        update_mode = edition["metrics"].get("requested_update", "full")
        if edition["format"] == 3:
            evidence, evidence_slots = edition["lineage"], edition["slot_lineage"]
        if recipe not in RECIPES or meta["format"] not in (1, 2):
            raise ValueError("Unsupported source checkpoint format")
    observations = []
    for row in episodes.execute("""SELECT e.*,s.id AS factor_id,s.hits,s.last_use,s.gain FROM episodes e
                                   LEFT JOIN synapses s ON s.id=e.id ORDER BY e.id"""):
        if row["factor_id"] is None:
            raise ValueError(f"Missing fast connection for episode {row['id']}")
        observations.append((Ledger.event(row), (row["hits"], row["last_use"], row["gain"])))
    has_config = episodes.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fast_options'").fetchone()
    option = episodes.execute("SELECT method FROM fast_options WHERE singleton=1").fetchone() if has_config else None
    fast_method = option["method"] if option is not None else "hebb"
    has_receipts = episodes.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='write_receipts'").fetchone()
    receipts = list(episodes.execute("SELECT source,request_id,fingerprint,episode_id FROM write_receipts")) if has_receipts else []
    return SourceState(identity["uuid"], identity["signature"], active, pointer["generation"],
                       digest, material_version, material_digest, recipe, fast_method, update_mode, lineage,
                       evidence, evidence_slots, observations, receipts)


def _groups_from_sources(observations, lineage):
    ids = {i for values in lineage.values() for i in values}
    groups = replay_groups([e for e, _ in observations if e.id in ids], ids)
    rebuilt = training_lineage(groups)
    if not groups or {k: sorted(v) for k, v in lineage.items()} != {k: sorted(v) for k, v in rebuilt.items()}:
        raise ValueError("Source checkpoint cannot be reconstructed from its trusted evidence")
    return groups


def _rebuild(encoder, stage, source, steps):
    metrics, version = None, None
    with closing(Ledger(stage / "episodes.sqlite3", encoder.signature, identity=source.identity)) as ledger:
        ledger.configure_fast(source.fast_method)
        with ledger.transaction():
            for start in range(0, len(source.observations), 32):
                batch = source.observations[start:start + 32]
                keys = encode_keys(encoder, [(event.text, event.claim) for event, _ in batch])
                for (event, usage), key in zip(batch, keys, strict=True):
                    ledger.restore(event, key, usage)
            ledger.db.executemany("INSERT INTO write_receipts VALUES(?,?,?,?)", source.receipts)
        with closing(Checkpoints(stage / "cortex.sqlite3", encoder, source.identity)) as store:
            if source.active is not None:
                groups = _groups_from_sources(source.observations, source.lineage)
                previous = store.load()
                candidate, metrics = fit(encoder, previous.head, groups, set(), steps, recipe=source.recipe)
                metrics["requested_update"] = source.update_mode
                if not passes_gate(metrics):
                    raise ValueError(f"Target checkpoint failed promotion checks: {metrics['checks']}")
                version = store.publish(previous, candidate, training_lineage(groups), metrics,
                                        slot_lineage=binding_lineage(groups))
                if source.evidence is not None:
                    supporting = _groups_from_sources(source.observations, source.evidence)
                    slots = binding_lineage(supporting)
                    if slots != source.evidence_slots:
                        raise ValueError("Source support is attached to different bindings")
                    version = store.publish_evidence(store.load(), training_lineage(supporting), slots)
                if store.load().version != version:
                    raise ValueError("Target checkpoint did not survive verification")
            checkpoint_hash = target_material = material_hash = None
            if version is not None:
                published, _, material, _ = validated_material(store.db, version, source.identity, encoder.signature)
                checkpoint_hash, target_material, material_hash = published["digest"], material["id"], material["digest"]
    return {"identity": source.identity, "episodes": len(source.observations),
            "source_signature": source.signature, "source_active": source.active,
            "source_generation": source.generation, "source_checkpoint_sha256": source.digest,
            "source_material_version": source.material_version, "source_material_sha256": source.material_digest,
            "target_signature": encoder.signature, "target_active": version,
            "target_checkpoint_sha256": checkpoint_hash, "replay_recipe": source.recipe, "fast_readout": source.fast_method,
            "target_material_version": target_material, "target_material_sha256": material_hash,
            "update_mode": source.update_mode,
            "training_sources": sum(len(v) for v in source.lineage.values()),
            "evidence_edition": source.evidence is not None,
            "target_checks": metrics["checks"] if metrics else None}


def migrate(source_dir, destination, encoder, *, steps=180):
    if os.path.lexists(destination):
        raise ValueError("Migration needs a new destination outside the source directory")
    source_dir, destination = Path(source_dir).resolve(), Path(destination).resolve()
    if (source_dir.is_relative_to(destination) or destination.is_relative_to(source_dir)
            or os.path.lexists(destination)):
        raise ValueError("Migration needs a new destination outside the source directory")
    if steps < 1 or not all((source_dir / f).is_file() for f in ("episodes.sqlite3", "cortex.sqlite3")):
        raise ValueError("Migration needs both source databases and positive training steps")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        databases = [stack.enter_context(closing(_existing(source_dir / name)))
                     for name in ("episodes.sqlite3", "cortex.sqlite3")]
        episodes, cortex = databases
        with writing(episodes), writing(cortex):
            captured = _capture(episodes, cortex)
            initial = _data_versions(databases)
        if captured.signature == encoder.signature:
            raise ValueError("Target and source use the same frozen representation space")
        with tempfile.TemporaryDirectory(prefix=".aca-migration-", dir=destination.parent) as container:
            stage = Path(container) / "state"
            report = _rebuild(encoder, stage, captured, steps)
            (stage / "migration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
            # Lock order matches normal replay publication. Concurrent use and forgetting
            # also change the ledger's SQLite data_version and invalidate this copy.
            with writing(episodes), writing(cortex):
                if initial != _data_versions(databases):
                    raise ConcurrentUpdate("Source changed during migration; retry with a fresh snapshot")
                if os.path.lexists(destination):
                    raise FileExistsError(f"Destination already exists: {destination}")
                stage.rename(destination)
    return report
