"""Windows LAN entry point. Credentials and process controls are local only."""
import argparse
import asyncio
from contextlib import contextmanager
import http.client
from ipaddress import IPv4Network
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import time

from .api import MobileAPI, network
from .chat import Chat

DEFAULT_PORT = 18443


def _interface(requested):
    import psutil
    active = psutil.net_if_stats()
    matches = []
    for name, addresses in psutil.net_if_addrs().items():
        if name not in active or not active[name].isup:
            continue
        if not requested and not name.casefold().startswith(("wlan", "wi-fi", "wifi", "无线局域网")):
            continue
        for item in addresses:
            if item.family != socket.AF_INET or not item.netmask or (requested and item.address != requested):
                continue
            prefix = IPv4Network((item.address, item.netmask), strict=False).prefixlen
            try:
                network(item.address, prefix)
            except ValueError:
                continue
            matches.append((item.address, prefix))
    if len(matches) != 1:
        raise ValueError("请用 --host 指定本机当前 Wi-Fi 的 IPv4 地址。")
    return matches[0]


@contextmanager
def exclusive(home):
    import msvcrt
    home.mkdir(exist_ok=True, parents=True)
    with (home / "service.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError("已有手机服务在运行，请先查看状态或停止。") from None
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _base(address, port):
    return f"https://{address}:{port}/v1"


def _check(identity, port):
    context = ssl.create_default_context(cadata=identity.ca.read_bytes())
    connection = http.client.HTTPSConnection(identity.address, port, context=context, timeout=5)
    try:
        connection.request("GET", "/v1/models", headers={"Authorization": "Bearer " + identity.key})
        reply = connection.getresponse()
        if reply.status != 200 or [m["id"] for m in json.loads(reply.read(4096))["data"]] != ["aca"]:
            raise ValueError("服务未通过认证检查。")
    finally:
        connection.close()


async def serve(home, weights, address, prefix, port):
    # Even a CPU-only Adam step can probe CUDA on accelerator builds of PyTorch.
    # Restrict this dedicated server before importing the learner, never the desktop.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import uvicorn
    from codex_qa import ask_codex
    from .identity import Identity

    identity = Identity.prepare(home, address)
    app = MobileAPI(Chat(weights, ask_codex), identity.key, address, prefix, port)
    config = uvicorn.Config(app, host=address, port=port, http="h11", ws="none", lifespan="off",
                            access_log=False, log_level="critical", server_header=False, proxy_headers=False,
                            limit_concurrency=24, backlog=24, timeout_keep_alive=5, timeout_graceful_shutdown=105,
                            ssl_keyfile=identity.chain, ssl_certfile=identity.chain,
                            ssl_keyfile_password=identity.password, h11_max_incomplete_event_size=16384)
    config.load()
    config.ssl.minimum_version = ssl.TLSVersion.TLSv1_2
    server = uvicorn.Server(config)
    running = home / "running.json"
    stop = home / "stop"
    running.unlink(missing_ok=True)
    stop.unlink(missing_ok=True)
    task = asyncio.create_task(server.serve())
    try:
        while not server.started and not task.done():
            await asyncio.sleep(0.05)
        if not server.started:
            await task
            raise ValueError("服务未能启动。")
        await asyncio.to_thread(_check, identity, port)
        running.write_text(json.dumps({"port": port, "pid": os.getpid()}), encoding="ascii")
        print(f"模型 aca    {_base(address, port)}", flush=True)
        print("使用 ACA-Mobile.cmd key 查看密钥。按 Ctrl+C 停止。", flush=True)
        while not task.done() and not stop.exists():
            await asyncio.sleep(0.5)
    finally:
        server.should_exit = True
        try:
            await task
        finally:
            await app.close()
            running.unlink(missing_ok=True)
            stop.unlink(missing_ok=True)


def main(argv=None):
    from .identity import Identity
    parser = argparse.ArgumentParser(description="本机 ACA 手机接口")
    parser.add_argument("command", nargs="?", choices=["serve", "status", "key", "stop", "rotate"], default="serve")
    parser.add_argument("--host", help="本机 IPv4，默认取唯一活动 Wi-Fi 地址")
    parser.add_argument("--port", default=DEFAULT_PORT, type=int)
    parser.add_argument("--data-dir", type=Path, help="独立测试目录，含凭据和手机记忆")
    args = parser.parse_args(argv)
    home = args.data_dir or Path(os.environ["LOCALAPPDATA"]) / "ACA" / "mobile"
    weights = (args.data_dir or Path("state") / "mobile") / "memory.safetensors"
    if args.command in ("serve", "rotate"):
        if not 1024 <= args.port <= 65535:
            parser.error("端口范围是 1024–65535。")
        with exclusive(home):
            if args.command == "rotate":
                info = Identity.read(home)
                Identity.prepare(home, info.address, rotate=True)
                print("已更换密钥。请重新启动服务并更新手机配置。")
            else:
                address, prefix = _interface(args.host)
                asyncio.run(serve(home, weights, address, prefix, args.port))
        return
    running = home / "running.json"
    if args.command == "key":
        if not sys.stdout.isatty():
            raise ValueError("请在本机终端查看密钥。")
        print("ACA 手机访问密钥")
        print(Identity.read(home).key)
        return
    if not running.is_file():
        raise ValueError("服务当前未运行。")
    status = json.loads(running.read_text(encoding="ascii"))
    if args.command == "status":
        info = Identity.read(home)
        _check(info, status["port"])
        print(f"模型 aca    {_base(info.address, status['port'])}")
        print(f"手机信任证书    {info.ca}")
        return
    # Local shutdown must remain possible after Wi-Fi or the certificate changes.
    import psutil
    if not psutil.pid_exists(status["pid"]):
        raise ValueError("上次进程已结束，可重新启动。")
    (home / "stop").touch()
    deadline = time.monotonic() + 110
    while running.exists():
        if time.monotonic() >= deadline:
            raise ValueError("服务仍在处理之前的请求，请稍后检查状态。")
        time.sleep(0.25)
    print("手机服务已停止。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except ImportError:
        sys.exit("请在手机服务使用的 Python 中安装 requirements-mobile.txt。")
    except FileNotFoundError:
        sys.exit("找不到本机凭据，请先启动 ACA 手机服务。")
    except ValueError as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("无法操作手机服务，请检查当前用户、网络、端口和证书。")
