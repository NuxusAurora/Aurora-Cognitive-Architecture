"""Explicit binding between two established identities. One atomic grant, no data migration."""
from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .learning import recover
from .personal import PERSONAL_KEYS
from .persistence import connect
from .service_records import Profile, SCOPES, STYLES, resolve
from .service_store import ServiceStore
from .weights import load_weights, staged_bytes


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _principal(db):
    row = db.execute("SELECT uuid, signature FROM identity WHERE singleton=1").fetchone()
    if not row or not all(row):
        raise ValueError("找不到普通主体的身份和底座签名。")
    return tuple(row)


def _database(directory):
    path = Path(directory) / "episodes.sqlite3"
    if not path.is_file() or path.is_symlink():
        raise ValueError("请先单独建立普通主体，再预览绑定。")
    return path.resolve()


def _grant(store):
    path = store.history / "binding.json"
    if path.is_symlink():
        raise ValueError("绑定文件需要普通文件。")
    return path


@dataclass(frozen=True)
class Lease:
    ledger: str
    signature: str
    database: str
    learner: str
    weights: str
    scopes: tuple
    generation: str

    def check(self, store, identity):
        """Recheck disk identities, including after a synchronous provider call."""
        path = _grant(store)
        database = Path(self.database)
        if (database.is_symlink() or str(database.resolve()) != self.database or store.history.is_symlink()
                or identity != self.learner or str(store.path.resolve()) != self.weights or not path.is_file()
                or path.read_bytes() != _bytes(asdict(self))):
            raise ValueError("绑定已改变或学习主体不符，请重新打开。")
        try:
            with closing(connect(self.database, readonly=True)) as db:
                if _principal(db) != (self.ledger, self.signature):
                    raise ValueError("普通会话身份或底座已变化。")
        except sqlite3.Error as exc:
            raise ValueError("无法核验普通主体。") from exc


def _read_grant(store):
    path = _grant(store)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_bytes())
        if (isinstance(data, dict) and set(data) == {"revoked"}
                and re.fullmatch("[0-9a-f]{32}", data["revoked"])):
            return None
        data["scopes"] = tuple(data["scopes"])
        lease = Lease(**data)
        if (not lease.scopes or tuple(s for s in SCOPES if s in lease.scopes) != lease.scopes
                or not re.fullmatch("[0-9a-f]{32}", lease.generation)
                or not all(isinstance(v, str) and v for k, v in data.items() if k != "scopes")):
            raise ValueError
        return lease
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("绑定文件无效，已停止共享。") from exc


def _epoch(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _legacy_conflicts(history, model, profile, scopes):
    """Flag comparable historical assertions. Never import or display either value."""
    current = {}
    style, disputed = resolve(profile.select("style", ""))
    conflicts = []
    for number, subject, relation, value, positive in history:
        key = subject, relation
        if key not in PERSONAL_KEYS or not value or relation == "经历":
            continue
        exclusive = relation != "喜欢"
        if key == ("用户", "喜欢") and value in STYLES.values() and "style" in scopes:
            if disputed:
                conflicts.append(number)
                continue
            exclusive = True
            values = [(STYLES[style.value], style.positive)] if style and style.value else []
        elif "profile" in scopes:
            if key not in current:
                current[key] = model.read(key)
                if current[key] is None:
                    raise ValueError("无法核验共享字段，已停止绑定。")
            values = current[key]
        else:
            continue
        if any((name == value and sign != bool(positive)) or
               (exclusive and name != value and positive and sign) for name, sign in values):
            conflicts.append(number)
    return conflicts


def _preview(store, database, db, scopes, unlink):
    model, version = store.snapshot()
    profile = Profile.read(model)
    identity, signature = _principal(db)
    existing = _read_grant(store)
    if existing:
        if existing.database != str(database) or existing.ledger != identity or existing.signature != signature:
            raise ValueError("学习文件绑定到另一主体。请先从原主体解除绑定。")
        existing.check(store, profile.identity)
        if not unlink and existing.scopes != scopes:
            raise ValueError("变更范围前请先解除原绑定。")
    elif unlink:
        raise ValueError("此学习文件尚未绑定。")
    scopes = existing.scopes if existing else scopes
    # Only IDs and fields leave the preview. No imported fact or nickname authorizes a link.
    history = db.execute("SELECT id, subject, relation, value, positive FROM episodes ORDER BY id").fetchall()
    legacy = [row[0] for row in history if row[1] in {"用户", "我们", "ACA"} or row[1] is None]
    data = {"operation": "unbind" if unlink else "bind", "ledger": identity, "database": str(database),
            "signature": signature, "learner": profile.identity, "weights": str(store.path.resolve()),
            "version": version, "scopes": list(scopes), "existing": existing.generation if existing else None,
            "grant_version": _epoch(_grant(store)),
            "watermark": history[-1][0] if history else 0, "legacy_review": legacy,
            "legacy_conflicts": [] if unlink else _legacy_conflicts(history, model, profile, scopes),
            "shared_events": len(profile.records), "imports": 0}
    data["confirm"] = hashlib.sha256(_bytes(data)).hexdigest()
    data["message"] = ("解除后两个入口独立运行，保留两侧数据。" if unlink else
                       "请核对两侧身份和范围。legacy_conflicts 标出可能冲突的旧事件编号。旧记录不迁入。")
    return data, model


def binding(directory, weights, *, scopes=SCOPES, confirm=None, unlink=False):
    if not scopes or not set(scopes) <= set(SCOPES):
        raise ValueError("请明确指定共享范围。")
    scopes = tuple(item for item in SCOPES if item in scopes)
    database = _database(directory)
    store = ServiceStore(weights, "binding")
    if not store.path.is_file() or store.path.is_symlink() or store.history.is_symlink():
        raise ValueError("请先用 chat --learn --personalize 创建独立学习主体。")
    try:
        if confirm is None:
            with closing(connect(database, readonly=True)) as db:
                return {"status": "preview", **_preview(store, database, db, scopes, unlink)[0]}
        with store.locked() as old, closing(connect(database)) as db:
            db.execute("BEGIN IMMEDIATE")
            data, model = _preview(store, database, db, scopes, unlink)
            if data["existing"] and not unlink:
                return {"status": "unchanged", **data}
            if not isinstance(confirm, str) or confirm != data["confirm"]:
                raise ValueError("预览已过期或核对码错误，请重新预览。")
            path = _grant(store)
            if unlink:
                # Keep only a revocation nonce. A pre-binding preview can never
                # grant access again after unbinding the same unchanged files.
                with staged_bytes(store.history, _bytes({"revoked": uuid4().hex})) as prepared:
                    prepared.replace(path)
                return {"status": "unbound", **data}
            # Check the complete active snapshot through a separate file before granting access.
            with staged_bytes(store.history, old) as replica:
                if recover(load_weights(replica)) != recover(model):
                    raise ValueError("独立副本与学习主体不一致。")
            lease = Lease(data["ledger"], data["signature"], str(database), data["learner"],
                          data["weights"], scopes, uuid4().hex)
            with staged_bytes(store.history, _bytes(asdict(lease))) as prepared:
                if store.path.read_bytes() != old or _epoch(path) != data["grant_version"]:
                    raise ValueError("预览后绑定目标已改变。")
                prepared.replace(path)
            return {"status": "bound", **data}
    except sqlite3.Error as exc:
        raise ValueError("无法核验普通主体的数据库。") from exc


def linked_store(directory, weights, source, *, identity=None, signature=None):
    database = _database(directory)
    store = ServiceStore(weights, source)
    lease = _read_grant(store)
    if (not lease or lease.database != str(database)
            or identity is not None and lease.ledger != identity
            or signature is not None and lease.signature != signature):
        raise ValueError("没有与当前主体匹配的绑定。")
    store.lease = lease
    store.start(create=False)
    return store
