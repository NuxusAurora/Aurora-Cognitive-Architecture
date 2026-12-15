"""Origin checks, expiry, memory isolation, and negative evidence."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from brain.discovery import Discoveries
from brain.episodic import EpisodeEncoder
from brain.meaning_feedback import forget_expression
from brain.meaning_signal import Signal
from brain.repair import DAY, Repair, assessments
from brain.service_records import Change, Profile, SCOPES
from brain.service_store import ServiceStore
from test_personal_session import PersonalFixture


CHAR = EpisodeEncoder.signature
FIRST = "补漏指南"
MIDDLE = "翻翻补漏指南"
FINAL = "看看补漏指南"


def observations():
    return (Repair(FIRST, "next", CHAR), Repair(MIDDLE, "next", CHAR, 1), Repair(FINAL, "next", CHAR, 2))


def simulated(sequence):
    profile = Profile("a" * 32)
    for day, item in enumerate(sequence, start=1):
        now = day * DAY
        profile = profile.apply((item.change(profile.identity),), now, now, "fixture")
    return profile


class EncodingTests(unittest.TestCase):
    def test_unverified_competitor_can_block_an_ambiguous_match_but_never_win(self):
        class Vectors:
            signature, dim = CHAR, 2

            def encode(self, texts):
                keys = {"留灯": [1., 0.], "熄灯": [0., 1.], "点灯": [.71, .70]}
                return torch.tensor([keys[s] for s in texts]).reshape(-1, 2)

        history = [Repair("留灯", "next", CHAR, parent) for parent in (None, 1, 2)]
        explicit = SimpleNamespace(conflicts={}, confirmed={})
        ready = Discoveries(Vectors(), simulated(history), 5, explicit)
        self.assertEqual(ready.suggest("点灯").action, "next")
        history.append(Repair("熄灯", "brief", CHAR))
        checked = Discoveries(Vectors(), simulated(history), 5, explicit)
        self.assertIsNone(checked.forecast("点灯"))
        self.assertEqual(checked.readout.predict("点灯").action, "next")
        self.assertIsNone(checked.suggest("点灯"))
        self.assertIsNone(checked.suggest("熄灯"))
        self.assertEqual(checked.suggest("留灯").action, "next")

    def test_two_cues_share_a_transaction_but_never_exchange_their_prediction_parent(self):
        replies = ("先核对什么", "先核对什么", "先核对什么")
        trials = [replace(t, response=s, response_parent=1 if n else None)
                  for n, (t, s) in enumerate(zip(observations(), replies))]
        profile = simulated(trials)
        self.assertEqual([Repair.read(profile.identity, r) for r in profile.records], trials)
        self.assertEqual(profile.records[-1].evidence, (2, 1))
        self.assertEqual(assessments(profile, CHAR, 3).pairs()[1][-1], MIDDLE)
        controls = assessments(profile, CHAR, 3, resolved=True)
        self.assertEqual(controls.examples(), [(1, replies[0], "next")])
        self.assertFalse(controls.pairs())
        forgotten = profile.apply(forget_expression(profile, replies[0]), 8 * DAY, 8 * DAY, "self")
        self.assertNotIn(replies[0], str(forgotten.fields()))
        self.assertNotIn(MIDDLE, str(forgotten.fields()))
        self.assertFalse(assessments(forgotten, CHAR, 8).groups)
        for altered in (replace(trials[0], response="/下一步"), replace(trials[0], response=FIRST),
                        replace(trials[0], response="", response_parent=1)):
            with self.assertRaises(ValueError):
                altered.change(profile.identity)

    def test_records_are_observations_with_one_prior_and_no_replacement(self):
        events = observations()
        profile = simulated(events)
        for n, record in enumerate(profile.records):
            self.assertEqual(Repair.read(profile.identity, record), events[n])
            self.assertFalse(record.replaces)
            self.assertEqual(record.evidence, (n,) if n else ())
            for invalid in (replace(record, scope="0" * 64), replace(record, value="null"),
                            replace(record, value=record.value + " ")):
                with self.assertRaises(ValueError):
                    Repair.read(profile.identity, invalid)
        self.assertNotIn("repair", SCOPES)
        self.assertTrue(assessments(profile, CHAR, 3).groups)
        self.assertFalse(assessments(profile, CHAR + "-v2", 3).groups)
        self.assertFalse(assessments(profile, CHAR, 3, excluded={MIDDLE}).groups)

    def test_malformed_observations_cannot_be_created(self):
        first = observations()[0]
        for row in (replace(first, action="other"), replace(first, text="/反馈"),
                    replace(first, action="delete"), replace(first, encoder=""),
                    replace(first, parent=True), replace(first, parent=-1),
                    replace(first, parent=1, action="reject")):
            with self.assertRaises(ValueError):
                row.change("a" * 32)

    def test_forget_covers_every_trial_and_explicit_relation_in_one_version(self):
        profile = simulated([*observations(), Signal(MIDDLE, partner="暗语"), Signal(MIDDLE, "status"),
                             Repair(MIDDLE, "reject", CHAR)])
        self.assertIn(MIDDLE, assessments(profile, CHAR, 6).conflicts)
        self.assertIn(MIDDLE, assessments(profile, CHAR + "-v2", 45).conflicts)
        changes = forget_expression(profile, MIDDLE + "！")
        self.assertEqual(sorted(c.kind for c in changes), ["meaning", "meaning", "repair"])
        forgotten = profile.apply(changes, 9 * DAY, 9 * DAY, "self")
        self.assertNotIn(MIDDLE, str(forgotten.fields()))
        self.assertFalse(assessments(forgotten, CHAR, 9).groups)
        self.assertFalse(forget_expression(forgotten, MIDDLE))


class PublicationTests(PersonalFixture):
    def test_live_commits_pin_identity_time_parent_and_encoder(self):
        store = ServiceStore(self.path, "self")
        who = store.start()
        first, second, third = observations()
        store.submit(store.view(), "核对什么", DAY, changes=(first.change(who),), occurred=DAY)
        before = store.view()
        for trial, identity, at, entered in (
                (second, "f" * 32, 2, 2), (second, who, 1, 1), (second, who, 1, 2),
                (second, who, 31, 31), (replace(second, encoder="else"), who, 2, 2),
                (replace(second, parent=9), who, 2, 2), (first, who, 1, 1)):
            with self.assertRaises(ValueError):
                store.submit(before, "later", entered * DAY, changes=(trial.change(identity),), occurred=at * DAY)
        with self.assertRaises(ValueError):
            store.submit(before, "bad", DAY, changes=(Change("repair", "a" * 64, "[]"),), occurred=DAY)
        self.assertEqual(before.version, store.view().version)
        store.submit(before, "second", 2 * DAY, changes=(second.change(who),), occurred=2 * DAY)
        current = store.view()
        lease = SimpleNamespace(scopes=SCOPES, check=Mock())
        linked = ServiceStore(self.path, "linked", lease=lease)
        linked.start(create=False)
        with self.assertRaisesRegex(ValueError, "共享"):
            linked.submit(current, "third", 3 * DAY, changes=(third.change(who),), occurred=3 * DAY)
        with self.assertRaisesRegex(ValueError, "共享"):
            linked.restore(current)
        self.assertEqual(current.version, store.view().version)
        self.assertNotIn(MIDDLE, store.journal.read_text(encoding="utf-8"))
        self.assertNotIn("second", store.journal.read_text(encoding="utf-8"))
