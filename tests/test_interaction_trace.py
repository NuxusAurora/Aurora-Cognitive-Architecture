"""The causally relevant column and the on-disk source are separate checks."""
import tempfile
from pathlib import Path
import unittest

import torch

from experiments.interaction_trace import run


class InteractionTrace(unittest.TestCase):
    def test_decoded_evidence_and_both_local_readouts_survive_reversible_intervention(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            result = run(Path(tmp))
        self.assertEqual(result["history"], "unavailable")
        self.assertTrue(result["verified"])
        self.assertTrue(result["unchanged"])
        for sample in ("initial", "response", "abstain"):
            record = result[sample]
            for layer in ("content", "initial", "response"):
                focus = record[layer]
                self.assertLessEqual(focus["error"], focus["tolerance"])
        self.assertEqual(result["initial"]["basis"], "attempt")
        check = result["initial"]["competition"]
        self.assertEqual({r["event"] for r in check["neurons"]}, set(range(2, 8)))
        self.assertLessEqual(check["error"], check["tolerance"])
        self.assertIn("competition", result["interventions"])
        self.assertEqual(result["response"]["basis"], "response")
        self.assertEqual(result["abstain"]["event"], "uncertain")
        for name, intervention in result["interventions"].items():
            self.assertEqual(intervention["before"], intervention["restored"])
            changed = intervention["changed"]
            if name == "content":
                self.assertEqual(changed["event"], "memory_error")
            else:
                self.assertEqual(changed["control"], intervention["before"]["control"])
                self.assertEqual(changed["event"], "proposal" if name == "unrelated" else "uncertain")
