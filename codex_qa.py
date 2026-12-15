"""Single-turn questions through the installed Codex CLI, independent of ACA."""
import json
import os
import subprocess
import tempfile


# Keep the user's CLI login, OS and network settings, never an enclosing thread or project config.
_ENV = {
    "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "WINDIR", "PATHEXT",
    "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "CODEX_HOME", "HTTPS_PROXY", "HTTP_PROXY",
    "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
}
_DISABLED = ("shell_tool", "unified_exec", "view_image", "multi_agent", "apps", "plugins", "hooks", "memories")
_COMMAND = (
    "codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--sandbox", "read-only",
    *(arg for feature in _DISABLED for arg in ("--disable", feature)),
    "-c", "project_doc_max_bytes=0", "-c", "skills.bundled.enabled=false", "-c", "skills.max_context_tokens=1",
    "-c", 'web_search="disabled"',
    "-c", 'developer_instructions="只回答当前问题，不调用工具、不操作文件、不执行命令。没有用户的个人记忆。"',
    "--json", "-",
)
_FAILED = "Codex 未能完成回答，请检查网络和 codex login status。"


def _final_answer(output):
    """Ignore progress and require a successful, text-only turn."""
    answer = ""
    completed = False
    for line in output.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise RuntimeError(_FAILED)
        kind = event.get("type")
        if kind in {"error", "turn.failed"}:
            raise RuntimeError(_FAILED)
        if kind == "turn.completed":
            completed = True
        if kind in {"item.started", "item.completed"}:
            item = event.get("item")
            # CLI notices such as a truncated skill catalog are error items, not failed turns.
            if not isinstance(item, dict) or item.get("type") not in ("agent_message", "reasoning", "error"):
                raise RuntimeError("Codex 返回了非问答事件，本次回答已忽略。")
            if (kind == "item.completed" and item["type"] == "agent_message"
                    and item.get("phase") in (None, "final_answer")):
                answer = item.get("text")
    if not completed or not isinstance(answer, str) or not answer.strip():
        raise RuntimeError(_FAILED)
    return answer.strip()


def ask_codex(question: str) -> str:
    """Pass the current text on stdin. Never resume a thread or echo raw CLI errors."""
    if not question.strip():
        raise ValueError("请输入要问 GPT 的问题。")
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV}
    try:
        with tempfile.TemporaryDirectory(prefix="aca-codex-") as directory:
            result = subprocess.run(
                _COMMAND, input=question.strip(), encoding="utf-8", cwd=directory, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if result.returncode:
            raise RuntimeError(_FAILED)
        return _final_answer(result.stdout)
    except FileNotFoundError:
        raise RuntimeError("找不到本机 Codex，请检查 codex 是否在 PATH 中。") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("Codex 回答超时，请稍后再试。") from None
    except (OSError, ValueError):
        raise RuntimeError(_FAILED) from None
