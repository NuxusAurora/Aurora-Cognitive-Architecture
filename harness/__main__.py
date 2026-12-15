"""Run the local console or CI-friendly isolated checks with python -m harness."""
import argparse
import json
import os
from pathlib import Path
import sys
import webbrowser

from .contracts import Config, Problem
from .scenarios import SCENARIOS


def parser():
    cli = argparse.ArgumentParser(prog="python -m harness", description="ACA 本机记忆工作台与独立回归评测")
    cli.add_argument("command", choices=("serve", "check", "bench"), nargs="?", default="serve",
                     help="serve 启动工作台，check 隔离评测，bench 离线测量耗时与内存")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--state", type=Path, help="独立可写记忆目录")
    source.add_argument("--weights", type=Path, help="只读打开已有权重文件")
    cli.add_argument("--personalize", action="store_true", help="使用独立 v4 个人学习与字符反馈模式")
    cli.add_argument("--model-dir", type=Path, default=Path(os.getenv("ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")),
                     help="本地语言模型目录，仅生成回答时加载")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                     help="本地语言模型的运行设备，默认自动选择")
    cli.add_argument("--idle-seconds", type=int, default=180, help="计算进程空闲回收时间，默认 180 秒")
    cli.add_argument("--offline", action="store_true", help="关闭 Codex 和所有 HTTP 模型连接")
    cli.add_argument("--port", type=int, default=0, help="本机端口，默认自动选择")
    cli.add_argument("--no-open", action="store_true", help="只打印地址，不自动打开页面")
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=("all", *(case.key for case in SCENARIOS)), help="check 的内置用例")
    selection.add_argument("--case-file", type=Path, help="check 的自定义 UTF-8 JSON 用例")
    cli.add_argument("--rounds", type=int, help="bench 的只读查询次数，默认 100")
    cli.add_argument("--with-local", action="store_true", help="bench 额外测量本地语言模型两次生成")
    return cli


def configuration(args):
    if not 0 <= args.port <= 65535 or not 1 <= args.idle_seconds <= 86400:
        raise Problem("端口范围 0–65535，空闲回收时间范围 1–86400 秒。")
    if args.command in ("check", "bench") and (args.state or args.weights or args.personalize):
        raise Problem(f"{args.command} 固定使用独立的临时主体，请去掉 --state、--weights 或 --personalize。")
    if args.command != "bench" and (args.rounds is not None or args.with_local):
        raise Problem("性能参数需要搭配 bench。")
    if args.rounds is not None and not 1 <= args.rounds <= 10000:
        raise Problem("查询次数范围 1–10000。")
    if args.command != "check" and (args.case or args.case_file):
        raise Problem("评测参数需要搭配 check。")
    if args.weights and (args.personalize or not args.weights.is_file() or args.weights.is_symlink()):
        raise Problem("--weights 需要实际存在的只读文件，可自动识别 v4，请勿另加 --personalize。")
    state = args.state or Path("state/harness-personal" if args.personalize else "state/harness")
    path = args.weights or state / "memory.safetensors"
    if path.is_symlink() or path.with_name(path.name + ".history").is_symlink():
        raise Problem("请选择真实的本地权重和历史目录。")
    return Config(path.absolute(), args.model_dir.absolute(), args.device,
                  bool(args.weights), args.personalize, args.offline, args.idle_seconds)


def check(args):
    from .evaluation import evaluate
    from .scenarios import select_cases
    selection = args.case or "all"
    if args.case_file:
        if args.case_file.stat().st_size > 65536:
            raise Problem("用例文件过大。")
        selection = json.loads(args.case_file.read_text(encoding="utf-8-sig"))
        if not isinstance(selection, dict):
            raise Problem("每个文件需要一个 JSON 对象。")
    select_cases(selection)
    import torch
    torch.set_num_threads(min(2, torch.get_num_threads()))
    result = evaluate(selection)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result["ok"] else 1


def main(argv=None):
    from brain.console import configure_output
    configure_output()
    args = parser().parse_args(argv)
    try:
        config = configuration(args)
        if args.command == "check":
            return check(args)
        if args.command == "bench":
            from .benchmark import benchmark
            report = benchmark(config, args.rounds or 100, args.with_local)
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
            return 0
        from .server import LocalServer
        with LocalServer(config, args.port) as server:
            print(f"ACA 记忆工作台  {server.url}/", flush=True)
            print("本机运行。按 Ctrl+C 退出，或在工作台的运行设置中关闭。", flush=True)
            if not args.no_open:
                try:
                    webbrowser.open(server.url + "/")
                except webbrowser.Error:
                    print("请复制上方地址到浏览器。", flush=True)
            server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        return 0
    except (OSError, Problem, ValueError, ImportError, RecursionError) as error:
        print(f"启动或执行失败。{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
