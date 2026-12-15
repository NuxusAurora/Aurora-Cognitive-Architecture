"""A writable conversation. Only user assertions enter the local learning path."""
import json

from . import memory_language
from .associations import portable_question
from .dialogue import gpt_reply, interact, query_weights
from .exploration import DEFAULT_BUDGET, Exploration
from .observations import correction, forget_request, observations


class LearningSession:
    def __init__(self, store, gpt=None, *, active=False, challenge=False, budget=DEFAULT_BUDGET, personal=None):
        if personal and (active or challenge or personal.store is not store):
            raise ValueError("个性化会话需要独立的学习主体，不能同时启动探索或证伪。")
        self.personal = personal
        self.store = store
        self.gpt = gpt
        self.pending = None
        self.exploration = Exploration(store, budget, challenge=challenge) if active or challenge else None

    def start(self):
        header = {"event": "session", "memory_only": True, "weights_only": True,
                  "read_only": False, "learning": True, "weights": str(self.store.path),
                  "gpt_enabled": self.gpt is not None}
        if self.personal:
            return {**header, **self.personal.start()}
        if self.exploration:
            header.update(active=True, budget=self.exploration.budget)
            if self.exploration.challenge:
                header["challenge"] = True
            return self.exploration.offer(header)
        model = self.store.read()
        if getattr(model, "format", "") == "aca-content-v4":
            raise ValueError("请用 chat --learn --personalize 打开该学习主体。")
        return header

    def handle(self, line):
        if self.personal:
            return self.personal.handle(line)
        text = line.strip()
        if not text:
            return None
        pending, self.pending = self.pending, None
        if text in {"/退出", "/exit"}:
            if self.exploration:
                self.exploration.cancel()
            return {"event": "end"}
        command, *rest = text.split(maxsplit=1)
        body = rest[0] if rest else ""
        try:
            if command in {"/探索", "/证伪"} and not self.exploration:
                session = Exploration(self.store)
                reply = session.control(text)
                if reply["event"] != "help":
                    self.exploration = session
                    mode = "本次会话只在使用 /GPT 时联网。" if self.gpt else ""
                    name = "主动证伪" if session.challenge else "主动求证"
                    reply["message"] = f"{name}已开启。{mode}用 /为什么 查看依据，/跳过 换题，/停止 暂停。"
                return reply
            if self.exploration:
                handled = self.exploration.control(text)
                if handled is not None:
                    return handled
            if command.lower() == "/gpt":
                if self.exploration:
                    self.exploration.cancel()
                return gpt_reply(self.gpt, body)
            reply = self._local(text, command, body, pending)
            if self.exploration:
                return self.exploration.after_turn(reply, body if command == "/问" else text)
            return reply
        except (OSError, ValueError, RuntimeError) as error:
            if self.exploration:
                self.exploration.cancel()
            return {"event": "memory_error", "message": f"记忆操作失败。{error}"}

    def _local(self, text, command, body, pending):
        expected = None
        if command == "/问":
            return query_weights(self.store.read(), body)
        if text == "/压缩":
            entry = self.store.update([], compact=True)
            if entry is None:
                return {"event": "unchanged", "message": "没有可进一步压缩的旧版记忆。"}
            message = f"已压缩并核对全部记忆。主文件从 {entry['old_bytes']} 字节减至 {entry['new_bytes']} 字节。"
            return {"event": "compacted", "message": message, **entry}
        if text == "/撤销":
            entry = self.store.undo()
            return {"event": "undone", "message": "已撤销上一次记忆更新。", **entry}
        if command == "/忘记":
            edits = forget_request(body)
            if not edits:
                return {"event": "help", "message": "请指定字段或完整陈述，例如 /忘记 我的昵称 或 /忘记 我喜欢围棋。"}
        elif command == "/记住":
            edits = observations(body)
        elif text.startswith("/"):
            return {"event": "help", "message": "可用 /记住、/问、/探索、/证伪、/忘记、/压缩、/撤销、/GPT 或 /退出。"}
        else:
            if portable_question(text):
                return query_weights(self.store.read(), text)
            edits = correction(text, pending[0]) if pending else []
            if edits:
                expected = pending[1]
            else:
                edits = observations(text)
            if not edits:
                if memory_language.general_request(text) or memory_language.interpret(text)[2]:
                    return query_weights(self.store.read(), text, None if self.exploration else self.gpt)
        if not edits:
            return {"event": "ignored", "message": "未保存。请明确描述个人信息、偏好或共同经历。"}
        entry = self.store.update(edits, expected=expected, input_line=text)
        if entry is None:
            message = "没有匹配的记忆。" if command == "/忘记" else "已经记住了。"
            return {"event": "unchanged", "message": message}
        if command == "/忘记":
            message = "已从当前模型移除。上一版本仍可撤销。"
            event = "forgotten"
        else:
            if len(edits) == 1 and edits[0].key[1] not in {"喜欢", "经历", "习惯"}:
                self.pending = (edits[0].key, entry["after"])
            fields = "、".join(dict.fromkeys("偏好" if field in {"喜欢", "偏好限定"} else field
                                            for _, field in entry["fields"]))
            message = f"已记住{fields}。"
            event = "learned"
        return {"event": event, "message": message, **entry}


def chat_learning(store, input_stream, output, *, json_lines=False, gpt=None, active=False, challenge=False,
                  budget=DEFAULT_BUDGET, personal=None):
    session = LearningSession(store, gpt, active=active, challenge=challenge, budget=budget, personal=personal)
    # Reject malformed files at startup, never silently start over.
    header = session.start()
    if json_lines:
        print(json.dumps(header, ensure_ascii=False, allow_nan=False), file=output, flush=True)
    else:
        if header["read_only"]:
            print("已载入只读学习权重。", file=output)
        else:
            print(f"持续学习已开启。记忆权重保存在 {store.path}", file=output)
        if personal:
            print("用 /依据 核对选择，/取消 放弃临时要求。", file=output)
        if header.get("observing"):
            print("已开启改口学习。没听懂时，换个说法会在本地记录前后短句和本次选择。用 /取消 跳过。", file=output)
        if header.get("semantics"):
            print("用 /理解 加一句话试试。用 /采用 仅选一次。用 /关联 第一句｜第二句 比较相似度。", file=output)
            if not header["read_only"]:
                print("用 /反馈 对 确认并学习，或用 /反馈 加进度、下一步、简短、详细、无关。", file=output)
                print("用 /同义 加另一种说法，/忘表达 加原句。", file=output)
        mode = "普通问题交给本机 Codex，/问 只查本地。" if gpt else "离线会话，已禁用 GPT。"
        if header.get("local_answers"):
            mode = "公共问题由本地模型回答。" + ("仅 /GPT 联网。" if gpt else "已禁用联网问答。")
        if session.exploration and gpt:
            mode = "只在明确使用 /GPT 时联网。"
        tips = "用 /退出 结束。" if header["read_only"] else "用 /忘记 指定内容，/撤销 恢复上一次更新，/退出 结束。"
        print(mode + tips, file=output, flush=True)
        if session.exploration:
            name, restart = ("主动证伪", "/证伪") if challenge else ("主动求证", "/探索")
            print(f"{name}已开启，每轮最多 {budget} 问。用 /为什么 查看依据，/跳过 换题，/停止 暂停，{restart} 重新开始。",
                  file=output, flush=True)
            prompt = memory_language.display(header)
            if prompt:
                print(prompt, file=output, flush=True)
    interact(session.handle, input_stream, output, json_lines)
