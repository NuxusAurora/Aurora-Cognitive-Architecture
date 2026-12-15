"""Optional Windows SSH client for the already provisioned Tencent endpoint."""
import argparse
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from .api import network

PUBLIC = "nuxusaurora.cn"
TARGET = "111.229.103.70"
BASE = f"https://{PUBLIC}/aca/v1"


def command(home, address, windows):
    ip = network(address, 32).network_address
    if ip.is_loopback:
        raise ValueError("请核对本机局域网地址。")
    exe = windows / "System32" / "OpenSSH" / "ssh.exe"
    return [str(exe), "-F", "none", "-NT", "-i", str(home / "relay_ed25519"),
            "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=10", "-R", f"127.0.0.1:28443:{ip}:18443", f"aca-relay@{TARGET}"]


def previous(tag, cmd):
    """Only reclaim an identical tunnel. A pid alone never authorizes termination."""
    try:
        proc = psutil.Process(int(tag.read_text(encoding="ascii")))
        if Path(proc.exe()) == Path(cmd[0]) and proc.cmdline()[1:] == cmd[1:]:
            return proc
    except (OSError, ValueError, psutil.Error):
        pass
    return None


def release(tag, proc):
    if proc is not None and proc.is_running():
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except psutil.NoSuchProcess:
            pass
    tag.unlink(missing_ok=True)


def supervise(folder, cmd, mobile):
    tag = folder / "child"
    proc = previous(tag, cmd)
    delay = 2
    connected = time.monotonic()
    try:
        while mobile.is_running() and not (folder / "stop").exists():
            if proc is None:
                proc = psutil.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                tag.write_text(str(proc.pid), encoding="ascii")
                connected = time.monotonic()
            if proc.is_running():
                time.sleep(1)
                if time.monotonic() - connected > 30:
                    delay = 2
                continue
            proc.wait()
            proc = None
            for _ in range(delay):
                if (folder / "stop").exists() or not mobile.is_running():
                    return
                time.sleep(1)
            delay = min(30, delay * 2)
    finally:
        release(tag, proc)


def status(key):
    # No redirects, proxies, URL credentials or requests to an unverified origin.
    conn = http.client.HTTPSConnection(PUBLIC, timeout=8)
    try:
        conn.connect()
        if conn.sock.getpeername()[0] != TARGET:
            raise ValueError("请核对腾讯云公网地址。")
        conn.request("GET", "/aca/v1/models", headers={"Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200 or [m["id"] for m in json.loads(response.read(4096))["data"]] != ["aca"]:
            raise ValueError(f"公网模型验证失败，HTTP {response.status}。")
        print(f"模型 aca    {BASE}")
    finally:
        conn.close()


def main():
    from .__main__ import _check, exclusive
    from .identity import Identity

    parser = argparse.ArgumentParser(description="ACA 腾讯云中转")
    parser.add_argument("action", choices=["run", "status", "stop"], default="run", nargs="?")
    action = parser.parse_args().action
    home = Path(os.environ["LOCALAPPDATA"]) / "ACA" / "mobile"
    folder = home / "relay"
    if action == "stop":
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "stop").touch()
        for _ in range(50):
            try:
                with exclusive(folder):
                    tag = folder / "child"
                    if tag.exists():
                        cmd = command(home, Identity.read(home).address, Path(os.environ["WINDIR"]))
                        proc = previous(tag, cmd)
                        if proc is None:
                            raise RuntimeError("上次中转进程已改变，请核对专用进程。")
                        release(tag, proc)
                    print("中转已停止，本机服务保持原状。")
                    return
            except ValueError:
                time.sleep(0.2)
        raise ValueError("请稍后再检查中转状态。")
    info = Identity.read(home)
    if action == "status":
        status(info.key)
        return
    with exclusive(folder):
        (folder / "stop").unlink(missing_ok=True)
        active = json.loads((home / "running.json").read_text(encoding="ascii"))
        mobile = psutil.Process(active["pid"])
        pin = (folder / "ca.sha256").read_text(encoding="ascii").strip()
        if active["port"] != 18443 or sha256(info.ca.read_bytes()).hexdigest() != pin:
            raise ValueError("地址、端口或证书已变化，请先更新腾讯云回源配置。")
        _check(info, active["port"])
        cmd = command(home, info.address, Path(os.environ["WINDIR"]))
        if not Path(cmd[0]).is_file() or not (home / "relay_ed25519").is_file():
            raise ValueError("缺少 Windows OpenSSH 或专用中转密钥。")
        print(f"正在连接 {BASE}   按 Ctrl+C 结束中转。", flush=True)
        supervise(folder, cmd, mobile)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    except Exception:
        sys.exit("请检查本机 ACA、网络及中转配置。")
