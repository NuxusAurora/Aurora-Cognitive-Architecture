"""A fresh local chat session shares only the identity's durable memory."""
import json
import uuid

from . import memory_language
from .dialogue import gpt_reply, interact, privacy_key
from .domain import training_cues
from .episodic import EpisodeEncoder
from .inquiry import Clarification
from .memory_language import display
from .personal import personal_claim, personal_question
from .runtime import ask


class ChatSession:
    def __init__(self, encoder, fast, store, source="local-chat", *, clarify=False, language=None, gpt=None,
                 personal=None):
        if not source.strip():
            raise ValueError("Chat input needs a source name")
        self.encoder, self.fast, self.store = encoder, fast, store
        self.source = source.strip()
        self.id = str(uuid.uuid4())
        self.writes = 0
        self.clarify = clarify
        self.language = language
        self.personal = personal
        self.gpt = None if personal else gpt
        if personal:
            lease = personal.store.lease
            if not lease or lease.ledger != fast.ledger.identity or lease.signature != encoder.signature:
                raise ValueError("普通主体与学习主体没有有效绑定。")
            personal.ledger_guard = self._mentions_ledger
        self.pending = None

    def _mentions_ledger(self, line, folded):
        now = self.fast.clock()
        subjects, relations = self.fast.ledger.question_vocabulary(now)
        return (any(privacy_key(word) in privacy_key(folded) for word in subjects | relations)
                or self.fast.ledger.mentions_value(line, now, normalize=privacy_key))

    def _guided_query(self, text, pending, is_query, vocabulary):
        subjects, relations = vocabulary or self.fast.ledger.question_vocabulary(self.fast.clock())
        key = memory_language.resolve(text, subjects, relations, pending, is_query)
        if isinstance(key, Clarification):
            self.pending = key
            return memory_language.clarification(key)
        if key is None and not is_query:
            return None
        if key is None:
            # Unsupported queries must not retrieve or reinforce unrelated experiences.
            return {"event": "query", "result": {"kind": "unknown", "route": "intent", "findings": []}}
        cue = training_cues(key.subject, key.relation)[0]
        return {"event": "query", "result": ask(self.encoder, self.fast, self.store, cue, key)}

    def handle(self, line):
        text = line.strip()
        if not text:
            return None
        if self.personal:
            # This is the only external routing gate when linked. Out-of-scope
            # local records still use the original ledger and its clarification.
            handled = self.personal.handle(text)
            if handled is not None:
                self.pending = None
                return handled
        command, *rest = text.split(maxsplit=1)
        body = rest[0] if rest else ""
        if command.lower() == "/gpt":
            return gpt_reply(self.gpt, body)
        if command == "/语言":
            if not body.strip() or self.language is None:
                return {"event": "help", "message": "用 /语言 加问题，需先接入独立语言模型。"}
            # Isolated generation cannot consume a pending clarification or write a fact.
            try:
                reply = self.language(body.strip())
            except (OSError, ValueError, RuntimeError) as error:
                return {"event": "language_error", "message": f"语言模型暂不可用。{error}"}
            return {"event": "language", "message": reply["text"], "signature": reply["signature"]}
        pending, self.pending = self.pending, None
        if text in {"/退出", "/exit"}:
            return {"event": "end"}
        if self.clarify and text == "/取消":
            return {"event": "cancelled", "message": "已取消追问。"}
        explicit = command in {"/记住", "/问"}
        if text.startswith("/") and (not explicit or not body.strip()):
            return {"event": "help", "message": "用 /记住 加经历原文，或用 /问 加问题。输入 /退出 结束。"}
        text = body.strip() if explicit else text
        if isinstance(self.encoder, EpisodeEncoder):
            return self._personal_input(text, command if explicit else None)
        claim, key, is_query = memory_language.interpret(
            text, forced=command == "/问", clarify=self.clarify, pending=pending)
        vocabulary = None
        if (self.gpt is not None and not explicit and pending is None
                and (claim is None or is_query) and memory_language.general_request(text)):
            vocabulary = self.fast.ledger.question_vocabulary(self.fast.clock())
            subjects, relations = vocabulary
            folded = text.casefold()
            if not any(word.casefold() in folded for word in subjects | relations):
                return gpt_reply(self.gpt, text)
        if command != "/记住":
            if self.clarify:
                if pending or is_query:
                    reply = self._guided_query(text, None if explicit else pending, is_query, vocabulary)
                    if reply is not None:
                        return reply
            elif is_query:
                return {"event": "query", "result": ask(self.encoder, self.fast, self.store, text, key)}
        if command == "/记住" or claim is not None:
            return self._store(text, claim)
        return {"event": "help", "message": "可以用 /记住 保存这段经历，或用 /问 查找记忆。"}

    def _store(self, text, claim):
        source = f"{self.source}/{self.id}/{self.writes + 1}"
        event_id = self.fast.remember(text, source=source, claim=claim)
        self.writes += 1
        return {"event": "stored", "id": event_id, "source": source}

    def _personal_input(self, text, command):
        if command == "/问" or (not command and personal_question(text)):
            return {"event": "query", "result": ask(self.encoder, self.fast, self.store, text)}
        claim = personal_claim(text)
        if claim:
            return self._store(text, claim)
        if (not command and memory_language.general_request(text)
                and not self.fast.ledger.mentions_value(text, self.fast.clock())):
            return gpt_reply(self.gpt, text)
        if not command and memory_language.interpret(text)[2]:
            return {"event": "query", "result": ask(self.encoder, self.fast, self.store, text)}
        return {"event": "ignored", "message": "未保存。请描述个人偏好、个人信息或共同经历。"}


def chat(encoder, fast, store, source, input_stream, output, *, json_lines=False, clarify=False, language=None,
         gpt=None, personal=None):
    session = ChatSession(encoder, fast, store, source, clarify=clarify, language=language, gpt=gpt, personal=personal)
    linked = personal.start() if personal else {}
    if json_lines:
        header = {"event": "session", "identity": fast.ledger.identity, "session": session.id,
                  "gpt_enabled": gpt is not None, **linked}
        if isinstance(encoder, EpisodeEncoder):
            header["memory_only"] = True
        print(json.dumps(header, ensure_ascii=False), file=output, flush=True)
    else:
        print("已连接 ACA。直接陈述或提问，输入 /退出 结束。", file=output, flush=True)
        if personal:
            print("已绑定学习主体。用 /依据 核对本轮选择。", file=output, flush=True)
        if isinstance(encoder, EpisodeEncoder):
            print("纯记忆模式。可说「我喜欢折纸」或「我们一起去了巴黎」。", file=output, flush=True)
        if linked.get("local_answers"):
            print("公共问题由本地模型回答。" + ("仅 /GPT 联网。" if gpt else "已禁用联网问答。"), file=output)
        elif gpt is not None:
            print("普通问题会通过本机 Codex 发给 GPT。/问 只查记忆，/GPT 只发送本次问题。", file=output, flush=True)
        else:
            print("离线会话，已禁用 GPT。", file=output, flush=True)
        if language is not None:
            print("输入 /语言 可单独测试本地模型。", file=output, flush=True)
        if clarify:
            print("已开启澄清。追问时可直接回复姓名或属性，输入 /取消 跳过。", file=output, flush=True)
    interact(session.handle, input_stream, output, json_lines)
