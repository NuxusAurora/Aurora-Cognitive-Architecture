"""Keep redirected command output readable by UTF-8 consumers on Windows."""
import os
import sys


def configure_output():
    if os.name == "nt" and not os.environ.get("PYTHONIOENCODING"):
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8")
