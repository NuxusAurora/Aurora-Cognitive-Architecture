"""Exercise the real read-only path, a superseded label, and both reversible interventions."""

from pathlib import Path
import tempfile
import unittest

import torch

from experiments.meaning_behavior import CORE, EXPECTED
from experiments.meaning_trace import run


class FeedbackMechanism(unittest.TestCase):
    def test_transfer_attribution_and_restoration(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            report = run(Path(root))
        self.assertEqual(report["revision"]["before"], EXPECTED["status"])
        self.assertEqual(report["revision"]["after"], EXPECTED["next"])
        self.assertTrue(report["revision"]["verified"])
        self.assertEqual(report["detached"], "unavailable")
        for key, event in (("accepted", "proposal"), ("rejected", "uncertain")):
            trial = report[key]
            self.assertEqual(trial["event"], event)
            for stage, width in (("content", 192), ("choice", 3)):
                focus = trial[stage]
                self.assertLessEqual(focus["error"], focus["tolerance"])
                self.assertEqual(len(focus["neurons"]), width)
        self.assertEqual({row["event"] for row in report["accepted"]["choice"]["neurons"]}, {3, 4, 6})
        for key in ("pair", "label", "unrelated", "content"):
            effect = report["interventions"][key]
            self.assertEqual(effect["before"], effect["restored"])
            if key in ("pair", "label"):
                self.assertNotEqual(effect["before"]["fixed_margin"], effect["changed"]["fixed_margin"])
                self.assertEqual(effect["changed"]["control"], CORE)
        results = {key: val["changed"] for key, val in report["interventions"].items()}
        self.assertEqual(results["label"]["answer"], EXPECTED["next"])
        self.assertEqual(results["unrelated"]["answer"], EXPECTED["next"])
        self.assertEqual(results["pair"]["event"], "uncertain")
        self.assertEqual(results["content"]["event"], "memory_error")
