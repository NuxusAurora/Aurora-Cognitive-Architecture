from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest

from brain.domain import Claim
from brain.migration import migrate
from brain.runtime import open_brain
from test_memory import FixtureEncoder
from test_migration import TargetEncoder


class ReceiptTests(unittest.TestCase):
    def test_parallel_clients_return_one_event_and_changed_payload_is_rejected(self):
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "source"
            clients = 6
            barrier = threading.Barrier(clients)

            def writer():
                barrier.wait(timeout=10)
                with open_brain(state, enc) as (fast, _):
                    return fast.remember("青崖喜欢纸牌。", source="client", request_id="m-37")

            with ThreadPoolExecutor(clients) as pool:
                futures = [pool.submit(writer) for _ in range(clients)]
                self.assertEqual([f.result(timeout=20) for f in futures], [1] * clients)
            with open_brain(state, enc) as (fast, _):
                for change in ({"importance": 0.3}, {"origin": "external"}, {"claim": Claim("青崖", "喜欢", "不同值")}):
                    with self.assertRaisesRegex(ValueError, "different observation"):
                        fast.remember("青崖喜欢纸牌。", source="client", request_id="m-37", **change)
                self.assertEqual(fast.ledger.watermark(), 1)
                self.assertEqual(fast.remember("青崖喜欢纸牌。", source="other", request_id="m-37"), 2)
                self.assertEqual(fast.remember("青崖喜欢纸牌。", source="client"), 3)
            target = Path(folder) / "new"
            alternate = TargetEncoder()
            migrate(state, target, alternate)
            with open_brain(target, alternate) as (fast, _):
                self.assertEqual(fast.remember("青崖喜欢纸牌。", source="client", request_id="m-37"), 1)
                self.assertEqual(fast.ledger.watermark(), 3)
                self.assertEqual(fast.ledger.db.execute("SELECT count(*) FROM write_receipts").fetchone()[0], 2)
