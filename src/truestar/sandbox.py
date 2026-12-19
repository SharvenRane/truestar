"""The sandbox profile: ``truestar --sandbox COMMAND ...`` (docs/CLI.md, Sandbox profile).

For a coding agent that runs Truestar inside a sandbox (no network, a working tree it may write, a wall
clock cap). The profile, for this process:

* refuses every network connection and name lookup to a host other than the local machine (TS2721);
* keeps every write the command line names (``-o``, ``--json-out``, ``--receipt``, ``--repro-dir`` and the
  other output flags) inside the working directory, and refuses one outside it (TS2721);
* puts Truestar's compile cache, and the Triton and Inductor caches, under ``.truestar/cache`` in the working
  directory instead of the home directory;
* refuses a GPU request (``--backends cuda``, ``--device cuda`` and the like) with TS2721 instead of
  waiting on a device, and hides GPUs so the default backend list is the CPU;
* stops the command after a wall clock cap (``--sandbox=SECONDS``, default 900) with TS2722, exit code 2.

The profile is a command line flag, not an environment switch, and it holds for the Truestar process; a
child process Truestar starts (a receipt rerun, a second process repeat) gets the cache and GPU settings
through the environment but not the network guard. Standard library only.
"""

from __future__ import annotations

import os
import re
import socket
import sys
import threading
from typing import Any, List, Optional, Sequence, Tuple

from .codes import CodedError

REFUSED, TIMED_OUT = "TS2721", "TS2722"
DEFAULT_SECONDS = 900.0
FLAG = "--sandbox"

# Parsed argument names that hold a path the command writes.
WRITE_DESTS = ("output", "out", "json_path", "json", "md", "receipt", "repro_dir", "rollout", "dst", "kit", "state")
# Parsed argument names that name a device or backend.
DEVICE_DESTS = ("backends", "backend", "device", "devices", "verify_device", "executor", "runtime")
_GPU = re.compile(r"\b(cuda|gpu|mps|xpu|rocm|hip|metal|vulkan|webgpu|npu|tpu)\b", re.I)
_LOCAL = ("localhost", "127.0.0.1", "::1", "0.0.0.0", "")


class SandboxRefused(CodedError, OSError):
    """The sandbox profile refused an action: a network connection, a write outside the working directory
    or a GPU request (TS2721)."""

    code = REFUSED

    def __init__(self, message: str):
        super().__init__(f"[{REFUSED}] sandbox: {message}")


def split_flag(argv: Sequence[str]) -> Tuple[List[str], Optional[float]]:
    """Take the leading ``--sandbox`` or ``--sandbox=SECONDS`` off a command line.

    Args:
        argv: the arguments after ``truestar``.

    Returns:
        (the rest of the arguments, the wall clock cap in seconds, or None without the flag).

    Raises:
        ValueError: SECONDS is not a positive number.

    Example:
        from truestar.sandbox import split_flag

        assert split_flag(["--sandbox", "check", "m.py"]) == (["check", "m.py"], 900.0)
        assert split_flag(["--sandbox=60", "check", "m.py"]) == (["check", "m.py"], 60.0)
        assert split_flag(["check", "m.py"]) == (["check", "m.py"], None)
    """
    argv = list(argv)
    if not argv or not (argv[0] == FLAG or argv[0].startswith(FLAG + "=")):
        return argv, None
    head = argv.pop(0)
    if head == FLAG:
        return argv, DEFAULT_SECONDS
    raw = head.split("=", 1)[1]
    try:
        seconds = float(raw)
    except ValueError:
        seconds = -1.0
    if not seconds > 0:
        raise ValueError(f"[TS021] {FLAG}={raw}: the wall clock cap is a positive number of seconds")
    return argv, seconds


def _inside(path: str, root: str) -> bool:
    p = os.path.realpath(os.path.join(root, path))  # a relative path is relative to the working directory
    r = os.path.realpath(root)
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:  # another drive
        return False


def refusal(args: Any, root: Optional[str] = None) -> Optional[str]:
    """Why the sandbox refuses a parsed command line, or None when it may run.

    Args:
        args: the parsed arguments (an argparse namespace).
        root: the working directory (default the current one).

    Returns:
        The message, or None.
    """
    root = os.path.abspath(root or os.getcwd())
    for dest in DEVICE_DESTS:
        v = getattr(args, dest, None)
        real = ",".join(p for p in v.split(",") if not p.strip().startswith("sim:")) if isinstance(v, str) else ""
        if real and _GPU.search(real):  # a simulated backend (sim:*) runs on the CPU
            return (f"--{dest.replace('_', '-')} {v} asks for a GPU; the sandbox profile runs on the CPU only "
                    "(rerun without --sandbox on a machine with the device)")
    for dest in WRITE_DESTS:
        v = getattr(args, dest, None)
        if isinstance(v, str) and v and not _inside(v, root):
            return (f"{v} is outside the working directory {root}; the sandbox profile writes only inside it "
                    "(give a path under the working directory)")
    return None


def _host(address: Any) -> str:
    if isinstance(address, (tuple, list)) and address:
        return str(address[0])
    if isinstance(address, (str, bytes)):  # an AF_UNIX path: local
        return "localhost"
    return str(address)


def _is_local(host: str) -> bool:
    h = host.strip("[]").lower()
    return h in _LOCAL or h.startswith("127.")


_ORIG: dict = {}


def _guard_network() -> None:
    if _ORIG:
        return
    _ORIG.update(connect=socket.socket.connect, connect_ex=socket.socket.connect_ex,
                 getaddrinfo=socket.getaddrinfo, create_connection=socket.create_connection)

    def connect(self, address):
        if self.family != getattr(socket, "AF_UNIX", None) and not _is_local(_host(address)):
            raise SandboxRefused(f"a network connection to {_host(address)} (the sandbox profile has no network)")
        return _ORIG.get("connect")(self, address)

    def connect_ex(self, address):
        if self.family != getattr(socket, "AF_UNIX", None) and not _is_local(_host(address)):
            raise SandboxRefused(f"a network connection to {_host(address)} (the sandbox profile has no network)")
        return _ORIG.get("connect_ex")(self, address)

    def getaddrinfo(host, *a, **k):
        name = host.decode() if isinstance(host, bytes) else str(host or "")
        if not _is_local(name):
            raise SandboxRefused(f"a name lookup of {name} (the sandbox profile has no network)")
        return _ORIG.get("getaddrinfo")(host, *a, **k)

    def create_connection(address, *a, **k):
        if not _is_local(_host(address)):
            raise SandboxRefused(f"a network connection to {_host(address)} (the sandbox profile has no network)")
        return _ORIG.get("create_connection")(address, *a, **k)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    socket.create_connection = create_connection


def leave() -> None:
    """Undo the network guard (tests; a command line process just exits)."""
    if _ORIG:
        socket.socket.connect = _ORIG["connect"]
        socket.socket.connect_ex = _ORIG["connect_ex"]
        socket.getaddrinfo = _ORIG["getaddrinfo"]
        socket.create_connection = _ORIG["create_connection"]
        _ORIG.clear()


def enter(root: Optional[str] = None, environ: Optional[dict] = None) -> dict:
    """Turn the profile on for this process: the network guard, the caches under the working directory and
    no visible GPU. Call before torch is imported (the GPU hiding is read when CUDA starts).

    Args:
        root: the working directory (default the current one).
        environ: the environment to change (default ``os.environ``).

    Returns:
        The environment variables it set.
    """
    env = os.environ if environ is None else environ
    root = os.path.abspath(root or os.getcwd())
    cache = os.path.join(root, ".truestar", "cache")
    set_: dict = {}
    for name, value in (("TRUESTAR_CACHE_DIR", cache), ("TRITON_CACHE_DIR", os.path.join(cache, "triton")),
                        ("TORCHINDUCTOR_CACHE_DIR", os.path.join(cache, "inductor"))):
        if not (env.get(name) and _inside(env[name], root)):
            set_[name] = value
    set_.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    env.update(set_)
    _guard_network()
    return set_


def start_timer(seconds: float, machine: bool, on_expire=None) -> threading.Timer:
    """Stop the process after ``seconds`` of wall clock with TS2722 (exit code 2): one JSON error document
    on stdout when ``machine``, else one line on stderr.

    Args:
        seconds: the cap.
        machine: the command prints machine output (--format json or agent).
        on_expire: called instead of exiting (tests); None exits the process.

    Returns:
        The started daemon timer.
    """
    from .agent import dumps, error_to_agent  # imported now, not from the timer thread

    def expire():
        msg = (f"the command ran past the sandbox wall clock cap of {seconds:g} s and was stopped "
               f"(raise it with {FLAG}=SECONDS)")
        # the real streams: a command may have sent sys.stdout to stderr while user code runs
        out, err = sys.__stdout__ or sys.stdout, sys.__stderr__ or sys.stderr
        try:
            if machine:
                out.write(dumps(error_to_agent(TIMED_OUT, msg)) + "\n")
            else:
                err.write(f"error [{TIMED_OUT}]: {msg}\n")
            out.flush()
            err.flush()
        finally:
            if on_expire is not None:
                on_expire()
            else:
                os._exit(2)

    t = threading.Timer(seconds, expire)
    t.daemon = True
    t.start()
    return t
