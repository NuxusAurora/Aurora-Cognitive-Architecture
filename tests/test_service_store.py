"""Crash/retry tests use isolated files and forcibly exit only the synthetic writer."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from brain.learning import recover
from brain.live_weights import LiveWeights
from brain.preferences import DECISIONS
from brain.service_records import Change, Profile
from brain.service_store import ServiceStore
from brain.personal_session import PersonalSession
from brain.weights import load_weights
from test_learning_controls import COMPLETE, CORE, QUESTION, version
from test_personal_session import PersonalFixture


CHILD = """
import os,sys,time,torch
from pathlib import Path
from brain.service_store import ServiceStore
from brain.personal_session import PersonalSession
from brain.service_records import Change
torch.set_num_threads(1)
path=Path(sys.argv[1]); mode=sys.argv[2]
store=ServiceStore(path,'user')
client=PersonalSession(store)
identity=client.start()['learner']
if mode=='start':
 print(identity)
elif mode=='writer':
 snapshot=store.view()
 print(snapshot.version,flush=True)
 input()
 try: store.submit(snapshot,'old',100,changes=[Change('style','','detail')],occurred=100)
 except ValueError: print('rejected')
 else: print('wrong')
else:
 replace=os.replace
 def crash(src,dst):
  if Path(dst)==path:
   if mode=='before': os._exit(21)
   replace(src,dst)
   os._exit(22)
  return replace(src,dst)
 os.replace=crash
 client.handle('我喜欢详细回答。')
"""


class Persist(PersonalFixture):
    def child(self, mode):
        p = subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(self.path), mode],
                             cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, encoding="utf8", env=dict(os.environ, PYTHONUTF8="1"))
        def cleanup():
            if p.poll() is None:
                p.kill()
                p.wait()
            for pipe in (p.stdin, p.stdout, p.stderr):
                pipe.close()
        self.addCleanup(cleanup)
        return p

    def test_first_open_is_atomic_and_second_process_cannot_commit_to_a_stale_revision(self):
        clients = [self.child("start") for _ in range(2)]
        ids = []
        for client in clients:
            out, err = client.communicate(timeout=120)
            self.assertEqual(client.returncode, 0, err)
            ids.append(out.strip())
        self.assertEqual(ids[0], ids[1])
        session = self.client()
        self.assertEqual(ids[0], session.store.identity)
        writer = self.child("writer")
        self.assertEqual(writer.stdout.readline().strip(), version(self.path))
        self.learn(session, "我喜欢简短回答。")
        after = version(self.path)
        out, err = writer.communicate("\n", timeout=120)
        self.assertEqual(writer.returncode, 0, err)
        self.assertEqual(out.strip(), "rejected")
        self.assertEqual(version(self.path), after)
        self.assertEqual(session.handle(QUESTION)["message"], CORE)

    def test_process_exit_on_each_side_of_atomic_replace_and_then_recovery(self):
        session = self.client()
        self.learn(session, "我喜欢简短回答。")
        initial = version(self.path)
        original_log = session.store.journal.read_bytes()
        for mode, code, expected in (("before", 21, CORE), ("after", 22, COMPLETE)):
            crash = self.child(mode)
            _, err = crash.communicate(timeout=120)
            self.assertEqual(crash.returncode, code, err)
            fresh = self.client()
            store = fresh.store
            self.assertFalse(store.marker.exists())
            self.assertEqual(set(self.root.iterdir()), {self.path, store.history})
            self.assertFalse(list(store.history.glob(".aca-stage-*")))
            self.assertEqual(fresh.handle(QUESTION)["message"], expected)
            self.assertEqual(fresh.handle("/依据")["sources"]["facts"][0]["origin"], "local_record")
            if mode == "before":
                self.assertEqual(version(self.path), initial)
                self.assertEqual(store.journal.read_bytes(), original_log)
            else:
                self.assertNotEqual(version(self.path), initial)
                self.assertEqual(fresh.handle("/撤销")["event"], "undone")
                self.assertEqual(fresh.handle(QUESTION)["message"], CORE)
                self.assertEqual(fresh.handle("/依据")["sources"]["facts"][0]["id"], 1)
            recover(load_weights(self.path))

    def test_idempotent_requests_wrong_payload_late_retry_and_no_plaintext_journal(self):
        session = self.client()
        line = "/请求 r-1 我喜欢简短回答。"
        self.learn(session, line)
        after = version(self.path)
        self.assertTrue(self.client().handle(line)["duplicate"])
        self.assertEqual(self.client().handle("/请求 r-1 我喜欢详细回答。")["event"], "memory_error")
        self.assertEqual(version(self.path), after)
        before = session.store.view()
        self.learn(session, "/请求 r-2 我喜欢详细回答。")
        self.assertEqual(session.handle("/撤销")["event"], "undone")
        self.assertTrue(session.handle("/请求 r-2 我喜欢详细回答。")["duplicate"])
        self.assertEqual(session.handle(QUESTION)["message"], CORE)
        with self.assertRaises(ValueError):
            session.store.submit(before, "old", 100, changes=(Change("style", "", "detail"),), occurred=100)
        data = session.store.journal.read_text(encoding="utf8")
        for part in ("我喜欢", "简短", "详细", "r-1", "r-2"):
            self.assertNotIn(part, data)
        self.assertEqual(len(data.splitlines()), 4)
        with self.assertRaises(ValueError):
            LiveWeights(self.path, "old").undo()
        with self.assertRaises(ValueError):
            LiveWeights(self.path, "old").update([])

    def test_corrupt_file_malformed_service_data_and_interrupted_update_are_rejected(self):
        session = self.client()
        self.learn(session, "我喜欢简短回答。")
        before = self.path.read_bytes()
        with patch("brain.service_store.learn", side_effect=ValueError("candidate failure")):
            self.assertEqual(session.handle("我喜欢详细回答。")["event"], "memory_error")
        self.assertEqual(self.path.read_bytes(), before)
        snapshot = session.store.view()
        read = snapshot.model.read
        with patch.object(snapshot.model, "read", side_effect=lambda k: None if k == DECISIONS else read(k)):
            with self.assertRaises(ValueError):
                Profile.read(snapshot.model)
        self.path.write_bytes(before[:40])
        self.assertEqual(session.handle("我喜欢详细回答。")["event"], "memory_error")
        self.assertEqual(self.path.read_bytes(), before[:40])
        self.path.write_bytes(before)
        last = json.loads(session.store.journal.read_text(encoding="utf8").splitlines()[-1])
        (session.store.history / ("undo-" + last["after"] + ".safetensors")).write_bytes(b"damaged")
        self.assertEqual(session.handle("/撤销")["event"], "memory_error")
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_recovery_does_not_follow_invalid_references_or_discard_a_backup(self):
        session = self.client()
        self.learn(session, "我喜欢简短回答。")
        store = session.store
        original = version(self.path)
        backup = store._backup(original)
        log = store.journal.read_bytes()
        for marker in (["../other", original, 0, "{}"], [False, original, 0, "[]"], None, 0):
            store.marker.write_text(json.dumps(marker), encoding="utf8")
            with self.assertRaises(ValueError):
                self.client()
            self.assertTrue(store.marker.exists() and backup.exists())
            self.assertEqual(version(self.path), original)
            self.assertEqual(store.journal.read_bytes(), log)
        store.marker.unlink()
        self.assertEqual(session.handle("/撤销")["event"], "undone")

    def test_writable_clone_rejects_foreign_history_and_retry_survives_client_change(self):
        session = self.client()
        line = "/请求 retries-1 我喜欢简短回答。"
        self.learn(session, line)
        saved = version(self.path)
        fresh = PersonalSession(ServiceStore(self.path, "other-client"), clock=self.clock)
        fresh.start()
        self.assertTrue(fresh.handle(line).get("duplicate"))
        self.assertEqual(saved, version(self.path))
        other = self.client("b")
        other_bytes = other.store.path.read_bytes()
        self.path.write_bytes(other_bytes)
        with self.assertRaises(ValueError):
            self.client()
        self.assertEqual(self.path.read_bytes(), other_bytes)

    def test_noop_removal_receipt_cannot_later_erase_a_new_preference(self):
        session = self.client()
        retry = "/请求 erase-1 /忘记 这项偏好"
        self.assertEqual(session.handle(retry)["event"], "unchanged")
        self.learn(session, "我喜欢简短回答。")
        expected = version(self.path)
        self.assertTrue(self.client().handle(retry).get("duplicate"))
        self.assertEqual(version(self.path), expected)
        self.assertEqual(session.handle(QUESTION)["message"], CORE)
        self.learn(session, "我的昵称是溪云。")
        answer = session.handle("/请求 erase-2 /忘记 我的昵称是溪山。")
        self.assertEqual(answer["event"], "unchanged")
        session.handle("我的昵称是什么？")
        fact, = session.handle("/依据")["sources"]["facts"]
        self.assertEqual(fact["origin"], "local_record")
