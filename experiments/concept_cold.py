"""Questions only, in an isolated interpreter without clustering or episodic memory."""
import json
from pathlib import Path
import subprocess
import sys


_GUARD = """
import sys
probing = sys.platform == 'win32'
def guard(event, args):
    if probing and event == 'subprocess.Popen':
        # Windows without WMI tries "ver". Deny it as an OS error so
        # platform.uname() can use sys.getwindowsversion() instead.
        raise PermissionError(event)
    if event in ('sqlite3.connect', 'subprocess.Popen', 'socket.connect'):
        raise AssertionError(event)
sys.addaudithook(guard)
if probing:
    import platform
    try:
        platform.uname()
    finally:
        probing = False
"""


_FIT = _GUARD + """
import json
sys.path.insert(0, sys.argv.pop(1))
sys.stdout.reconfigure(encoding='utf-8')
for name in ('brain.hierarchy', 'brain.concepts', 'brain.concept_queries', 'brain.concept_training',
             'brain.concept_weights', 'brain.live_weights', 'brain.persistence', 'brain.backbone',
             'brain.language', 'experiments', 'transformers', 'codex_qa'):
    sys.modules[name] = None
def forbidden(*args, **kwargs):
    raise AssertionError('teacher or probe')
from brain import concept_paths
concept_paths.resolve = concept_paths.concept_question = forbidden
from main import parser, run
from brain.experience_objective import NoStructure
try:
    raise SystemExit(run(parser().parse_args()))
except NoStructure as error:
    print(json.dumps({'status': 'no_structure', 'reason': str(error)}))
except ValueError as error:
    print(json.dumps({'status': 'unpublished', 'reason': str(error)}))
"""


def isolated_fit(memory, destination, *, refine=False, evidence=False, corroborate=False, details=False):
    """Only the memory and a new path cross this boundary. No probes or gold files."""
    memory, destination = Path(memory).absolute(), Path(destination).absolute()
    data = memory.read_bytes()
    if destination.exists() or list(memory.parent.iterdir()) != [memory]:
        raise ValueError("训练目录应只有主记忆，输出应为新文件。")
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-I", "-B", "-c", _FIT, root, "--weights", memory.name,
               "consolidate-concepts", destination, "--self-supervised"]
    if refine:
        command.append("--refine")
    if evidence:
        command.append("--evidence")
    if corroborate:
        command.append("--corroborate")
    if details:
        command.append("--details")
    result = subprocess.run(command, cwd=memory.parent,
                            encoding="utf-8", capture_output=True, timeout=180)
    if result.returncode:
        raise AssertionError(result.stderr)
    report = json.loads(result.stdout)
    report.setdefault("status", "published")
    if (memory.read_bytes() != data or list(memory.parent.iterdir()) != [memory]
            or destination.is_file() != (report["status"] == "published")):
        raise AssertionError("isolated fit changed its input or misreported publication")
    return report


_DRIVER = _GUARD + """
sys.path.insert(0, sys.argv.pop(1))
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
for name in ('brain.ledger', 'brain.persistence', 'brain.checkpoints', 'brain.consolidation',
             'brain.runtime', 'brain.backbone', 'brain.language', 'brain.content',
             'brain.content_training', 'brain.weights', 'brain.live_weights', 'brain.learning',
             'brain.concept_training', 'brain.concepts', 'brain.hierarchy', 'brain.concept_queries',
             'brain.experience_training', 'brain.experience_objective', 'brain.evidence_objective', 'brain.detail_training',
             'experiments', 'transformers', 'codex_qa'):
    sys.modules[name] = None
if sys.argv.pop(1) in ('experience', 'evidence', 'dual'):
    sys.modules['brain.concept_weights'] = None
    import brain.concept_paths as grammar
    def forbidden(*args, **kwargs):
        raise AssertionError('grouping, votes or episode parsing during inference')
    grammar.resolve = grammar.reports = forbidden
from main import parser, run
raise SystemExit(run(parser().parse_args()))
"""


def cold_answers(path, questions, *, experience=False, evidence=False, details=False):
    path = Path(path).absolute()
    data = path.read_bytes()
    if list(path.parent.iterdir()) != [path]:
        raise ValueError("评估目录应只有概念权重。")
    root = Path(__file__).resolve().parents[1]
    reader = "dual" if details else "evidence" if evidence else "experience" if experience else "concepts"
    result = subprocess.run([sys.executable, "-I", "-B", "-c", _DRIVER, root, reader, "--concepts", path.name,
                             "chat", "--offline", "--jsonl"], cwd=path.parent,
                            input="\n".join(questions) + "\n/退出\n", encoding="utf-8",
                            capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError(result.stderr)
    start, *rows, end = [json.loads(line) for line in result.stdout.splitlines()]
    if (not start["read_only"] or start["gpt_enabled"] or end["event"] != "end" or len(rows) != len(questions)
            or start["format"] != f"aca-{reader}-v1"
            or data != path.read_bytes() or list(path.parent.iterdir()) != [path]):
        raise AssertionError("cold read did not preserve the snapshot or the question stream")
    return [r["result"] for r in rows]
