"""Lazily own two independent runtimes. Only the text generator needs transformers or CUDA."""
import multiprocessing
import os
import signal
from time import monotonic

from .contracts import Cancelled, Problem


def rss(pid):
    """Return resident bytes or an explicit unknown when the host cannot report them."""
    if pid is None:
        return 0
    try:
        import psutil
    except ImportError:
        return None
    try:
        return psutil.Process(pid).memory_info().rss
    except (OSError, psutil.Error):
        return None


class _Learner:
    def __init__(self, config):
        self.config = config
        self.memory = None

    def run(self, request, report, cancel):
        op = request["op"]
        if op == "evaluate":
            from .evaluation import evaluate
            return evaluate(request["case"], report, cancel.is_set)
        if op == "reset":
            if self.memory is not None:
                self.memory.reset()
            return {}
        if self.memory is None:
            from .memory import Memory
            self.memory = Memory(self.config)
        report({"phase": op})
        if op == "turn":
            return self.memory.turn(request["client"], request["text"], ask=request["ask"],
                                    version=request.get("version"))
        if op == "library":
            return self.memory.library(request["search"], request["offset"])
        if op == "trace":
            return self.memory.trace(request["text"], request["version"])
        raise Problem("未知模型操作。")

    def usage(self):
        return {}


class _Generator:
    def __init__(self, directory, device):
        from brain.language import FrozenLanguage
        self.language = FrozenLanguage(directory, device)

    def run(self, request, report, cancel):
        if request["op"] != "generate":
            raise Problem("语言模型只接受单次提问。")
        try:
            _ = self.language.backbone
            report({"phase": "generating"})
            return self.language(request["text"])
        except Exception:
            raise Problem("本地生成失败。请检查模型目录、输入长度和设备可用内存。") from None

    def usage(self):
        import torch
        data = {"language": True, "gpu": None}
        if torch.cuda.is_initialized():
            data["gpu"] = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}
        return data


def _execute(models, request, pipe, cancel):
    try:
        result = models.run(request, lambda item: pipe.send(("progress", item)), cancel)
        return "result", result
    except Cancelled as exc:
        return "cancelled", str(exc)
    except Problem as exc:
        return "error", str(exc)
    except ImportError:
        return "error", "依赖不完整，请在当前 Python 环境中安装 requirements.txt。"
    except ValueError as exc:
        message = str(exc)
        return "error", message[:300] if "/" not in message and "\\" not in message else "无法读取当前权重。"
    except OSError:
        return "error", "读写失败，请检查权重目录、文件锁和剩余空间。"
    except Exception:
        return "error", "模型操作遇到错误，请检查权重或释放模型后重试。"


def _worker(runtime, options, pipe, cancel):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.pop("ACA_HARNESS_API_KEY", None)
    try:
        try:
            import torch
            torch.set_num_threads(min(2, torch.get_num_threads()))
            models = runtime(*options)
        except (ImportError, OSError):
            pipe.send(("error", "无法加载计算依赖，请检查 Python 环境与 requirements.txt。", {}))
            return
        while (request := pipe.recv()) is not None:
            kind, value = _execute(models, request, pipe, cancel)
            pipe.send((kind, value, models.usage()))
            del request, value
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        pipe.close()


class _Process:
    """The caller serializes call/release. Status may be read from other request threads."""

    def __init__(self, runtime, options, clock):
        self.runtime, self.options = runtime, options
        self.clock = clock
        self.process = self.pipe = self.stop_event = None
        self.pid = None
        self.usage = {}
        self.last_used = 0
        self.starts = 0

    def _start(self):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        event = ctx.Event()
        process = ctx.Process(target=_worker, args=(self.runtime, self.options, child, event),
                              name="ACA " + self.runtime.__name__.lstrip("_"))
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.process, self.pipe, self.stop_event = process, parent, event
        self.pid = process.pid
        self.starts += 1

    def call(self, request, report, cancelled):
        if cancelled.is_set():
            raise Cancelled("已停止操作。")
        if self.process and not self.process.is_alive():
            self.release()
        if self.process is None:
            if request["op"] == "reset":
                return {}
            report({"phase": "languageLoading" if self.runtime is _Generator else "loading"})
            self._start()
        self.stop_event.clear()
        try:
            self.pipe.send(request)
            while True:
                if cancelled.is_set():
                    if self.runtime is _Generator:
                        # A read-only single-turn generator has neither a writer nor a draft to lose.
                        if self.process.is_alive():
                            self.process.terminate()
                        self.release()
                        raise Cancelled("已停止本地生成。")
                    self.stop_event.set()
                if not self.pipe.poll(0.1):
                    if not self.process.is_alive():
                        raise EOFError
                    continue
                kind, value, *stats = self.pipe.recv()
                if kind == "progress":
                    report(value)
                    continue
                self.usage = stats[0]
                if kind == "cancelled":
                    raise Cancelled(value)
                if kind == "error":
                    if self.runtime is _Generator:
                        self.release()
                    raise Problem(value)
                return value
        except (EOFError, OSError):
            self.release()
            raise Problem("计算进程已停止，请核对记忆后再操作。本次请求不会自动重发。") from None
        finally:
            self.last_used = self.clock()

    def expire(self, seconds):
        if self.pid and (self.clock() - self.last_used >= seconds or not self.process.is_alive()):
            self.release()

    def release(self):
        if not self.process:
            return
        try:
            if self.process.is_alive():
                try:
                    self.pipe.send(None)
                except (OSError, EOFError):
                    pass
            self.pipe.close()
            self.process.join(timeout=4)
            if self.process.is_alive():
                # Only called outside an active operation or when its pipe is already lost.
                self.process.terminate()
                self.process.join()
            self.process.close()
        finally:
            self.process = self.pipe = self.stop_event = self.pid = None
            self.usage = {}


class Compute:
    """Allocate nothing at launch. Give the generator no learner path or conversation."""

    def __init__(self, config, *, clock=monotonic):
        self.idle_seconds = config.idle_seconds
        self.memory = _Process(_Learner, (config,), clock)
        self.generator = _Process(_Generator, (config.model_dir, config.device), clock)

    @property
    def starts(self):
        return self.memory.starts + self.generator.starts

    def call(self, request, report, cancelled):
        worker = self.generator if request["op"] == "generate" else self.memory
        return worker.call(request, report, cancelled)

    def status(self):
        memory, language = rss(self.memory.pid), rss(self.generator.pid)
        combined = memory + language if memory is not None and language is not None else None
        return {"loaded": bool(self.memory.pid or self.generator.pid), "starts": self.starts,
                "workerRss": combined, "memoryRss": memory, "languageRss": language,
                "serverRss": rss(os.getpid()), "idleSeconds": self.idle_seconds,
                "language": self.generator.usage.get("language", False), "gpu": self.generator.usage.get("gpu")}

    def expire(self):
        self.generator.expire(self.idle_seconds)
        self.memory.expire(self.idle_seconds)

    def release(self):
        self.generator.release()
        self.memory.release()
