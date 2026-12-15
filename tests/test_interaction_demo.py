"""Swapping only the spontaneous follow-up must swap the action, including after reload."""
from pathlib import Path
import tempfile
import unittest

from experiments.interaction_demo import replay


class SwappedHistory(unittest.TestCase):
    def test_fresh_wording_tracks_history_then_current_project_after_consent(self):
        with tempfile.TemporaryDirectory() as root:
            left, right = replay(Path(root))
            self.assertEqual(left["attempts"], right["attempts"])
            self.assertEqual(left["novel"], right["novel"])
            self.assertNotIn(left["novel"], left["attempts"])
            self.assertNotEqual(left["followups"], right["followups"])
            for result, expected, later in (
                    (left, "先测试重启，这项还没测。", "先测试网络，这项还没测。"),
                    (right, "已测登录。重启还没测。", "已测重启。网络还没测。")):
                self.assertEqual(result["initial"], "uncertain")
                self.assertEqual(result["outcomes"], [None, True, True])
                self.assertEqual(result["demonstrations"], 0)
                self.assertEqual(result["first"], "proposal")
                self.assertEqual(result["display"], expected)
                self.assertEqual(result["repeat"], "proposal")
                self.assertEqual(result["direct"], [expected] * 3)
                self.assertEqual(result["new_report"], later)
                self.assertEqual(result["undone"], expected)
                self.assertEqual(result["forgotten"], "uncertain")
                self.assertEqual(result["restored"], "proposal")
                self.assertTrue(result["source_unchanged"])
                self.assertIn("命中 2 天", result["why"])
