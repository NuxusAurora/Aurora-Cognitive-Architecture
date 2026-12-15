"""Runtime isolation. Start real clients in interpreters without optional backends."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from experiments.concept_cold import _GUARD


ROOT = Path(__file__).resolve().parents[1]
START = _GUARD + """
import sys, socket
from pathlib import Path
import torch
torch.set_num_threads(1)
def blocked(*args, **kwargs):
    raise AssertionError('offline memory attempted a network request')
socket.socket.connect = socket.create_connection = blocked
forbidden = {'sqlite3','transformers','codex_qa','brain.runtime','brain.language',
             'brain.learner_link','brain.backbone'}
path = Path(sys.argv[1])
"""


class ClientBoundaries(unittest.TestCase):
    def isolated(self, start, script):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", "-c", START + start + """
class Isolation:
    def find_spec(self, fullname, path, target=None):
        if fullname in forbidden or fullname.split('.')[0] in {'tests', 'experiments'}:
            raise AssertionError('unexpected optional module: ' + fullname)
sys.meta_path.insert(0, Isolation())
""" + script + """
if forbidden.intersection(sys.modules):
    raise AssertionError(forbidden.intersection(sys.modules))
""", str(Path(directory) / "weights")], cwd=ROOT, timeout=90, capture_output=True,
                encoding="utf8", env=dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_client_works_if_personal_services_are_unavailable(self):
        self.isolated("""
forbidden.update({'brain.service_store','brain.service_records','brain.personal_session',
                  'brain.response_style','brain.progress','brain.service_habits','brain.service_trace'})
""", """
from brain.live_weights import LiveWeights
from brain.live_session import LearningSession
session = LearningSession(LiveWeights(path, 'legacy'))
session.start()
assert session.handle('我的昵称是山禾。')['event'] == 'learned'
assert session.handle('我的昵称是什么？')['result']['findings'][0]['value'] == '山禾'
""")

    def test_standalone_learning_and_undo_work_without_a_ledger_model_or_network(self):
        self.isolated("""
forbidden.update({'brain.meaning','brain.meaning_session','brain.meaning_feedback','brain.meaning_encoder',
                  'brain.meaning_signal'})
""", """
from brain.personal_session import PersonalSession
from brain.service_store import ServiceStore
from brain.live_session import LearningSession
store = ServiceStore(path, 'isolation')
session = LearningSession(store, personal=PersonalSession(store))
session.start()
assert session.handle('我喜欢简短回答。')['event'] == 'learned'
assert session.handle('我的昵称是栀子。')['event'] == 'learned'
assert session.handle('/撤销')['event'] == 'undone'
assert session.handle('我喜欢什么？')['result']['findings'][0]['value'] == '简短回答'
assert session.handle('什么是递归？')['event'] == 'private'
assert session.handle('/GPT 问题')['event'] == 'help'
assert not list(path.parent.rglob('*.sqlite3'))
""")

    def test_character_feedback_needs_no_pretrained_model_or_evaluation_material(self):
        self.isolated("forbidden.add('brain.meaning_encoder')\n", """
from brain.meaning_session import MeaningSession
from brain.service_store import ServiceStore
from brain.episodic import EpisodeEncoder
session = MeaningSession(ServiceStore(path, 'isolated'), EpisodeEncoder())
assert session.handle('/反馈 简短 白纸黑字')['event'] == 'learned'
assert session.handle('白纸黑字')['decision']['action'] == 'brief'
assert session.handle('/GPT 你好')['event'] == 'help'
assert not list(path.parent.rglob('*.sqlite3'))
""")
