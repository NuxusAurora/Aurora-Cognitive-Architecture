import os
from pathlib import Path
import subprocess
import sys
import unittest


class ConsoleTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows redirected console encoding")
    def test_redirected_output_is_utf8_without_terminal_settings(self):
        env = {**os.environ, "PYTHONUTF8": "0"}
        env.pop("PYTHONIOENCODING", None)
        result = subprocess.run([sys.executable, "-B", "main.py", "--help"],
                                cwd=Path(__file__).resolve().parents[1], env=env,
                                capture_output=True, check=True)
        self.assertIn("实测显存", result.stdout.decode("utf-8"))
