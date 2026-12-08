"""Build records for CI and release runs: ``truestar attest provenance`` (docs/ATTEST.md).

A build record says which source, command, builder and dependencies produced a set of files. It is
written in the SLSA build provenance v1 layout (slsa.dev/spec/v1.2/build-provenance), so stock
readers of that format take it: ``buildDefinition`` (``buildType``, ``externalParameters``,
``internalParameters``, ``resolvedDependencies``) and ``runDetails`` (``builder.id``,
``builder.version``, ``metadata`` with ``invocationId``, ``startedOn``, ``finishedOn``). The field
names are the format's; the build type is Truestar's own URI (:data:`BUILD_TYPE`), whose external
parameters are the command line, the source (repository, ref, commit, dirty) and, on GitHub
Actions, the workflow. The subjects are the produced files by sha256.

Nothing here signs with a fixed key: the caller passes a key (``truestar attest keygen``), or asks
for the unsigned statement (``--unsigned``) and signs it elsewhere. Nothing here imports torch.
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

BUILD_TYPE = "https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#cirun-v1"
BUILDER_LOCAL = "https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#builder-local"
_PACKAGES = ("truestar", "torch", "numpy", "numba", "llvmlite", "triton", "cryptography")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(root: str, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, check=True,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ""


def scrub_url(url: str) -> str:
    """A repository URL without credentials (``https://user:token@host/x`` gives ``https://host/x``).

    Args:
        url: the URL as git reports it.

    Returns:
        The URL with any user info removed.
    """
    return re.sub(r"^([a-z][a-z0-9+.-]*://)[^/@]*@", r"\1", url.strip(), flags=re.I)


def source(root: str) -> Dict[str, Any]:
    """The source a run built from: repository URL (no credentials), ref, commit and dirty state."""
    env = os.environ
    if env.get("GITHUB_ACTIONS") == "true" and env.get("GITHUB_SHA"):
        repo = f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{env.get('GITHUB_REPOSITORY', '')}"
        commit, ref = env["GITHUB_SHA"], env.get("GITHUB_REF", "")
    else:
        repo = scrub_url(_git(root, "config", "--get", "remote.origin.url"))
        commit = _git(root, "rev-parse", "HEAD")
        ref = _git(root, "symbolic-ref", "-q", "HEAD")
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no")) if commit else None
    return {"repository": repo or None, "ref": ref or None, "commit": commit or None, "dirty": dirty}


def builder() -> Dict[str, Any]:
    """The builder id and the invocation id: GitHub Actions when its variables are set, else local."""
    env = os.environ
    if env.get("GITHUB_ACTIONS") == "true":
        hosted = env.get("RUNNER_ENVIRONMENT", "github-hosted")
        server = env.get("GITHUB_SERVER_URL", "https://github.com")
        inv = (f"{server}/{env.get('GITHUB_REPOSITORY', '')}/actions/runs/{env.get('GITHUB_RUN_ID', '')}"
               f"/attempts/{env.get('GITHUB_RUN_ATTEMPT', '1')}")
        workflow = {"ref": env.get("GITHUB_WORKFLOW_REF"), "event": env.get("GITHUB_EVENT_NAME"),
                    "runner_os": env.get("RUNNER_OS"), "runner_arch": env.get("RUNNER_ARCH")}
        return {"id": f"https://github.com/actions/runner/{hosted}", "invocation": inv, "workflow": workflow}
    return {"id": BUILDER_LOCAL, "invocation": None, "workflow": None}


def _package_versions() -> Dict[str, Optional[str]]:
    from importlib import metadata
    out: Dict[str, Optional[str]] = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def predicate(command: Sequence[str], root: str, materials: Sequence[str] = (), started: Optional[str] = None,
              finished: Optional[str] = None, exit_status: Optional[int] = None) -> Dict[str, Any]:
    """The build record of one run, in the SLSA build provenance v1 layout.

    Args:
        command: the command line the run executed (recorded, not run here).
        root: the source checkout (git is asked for its commit and state).
        materials: input files (lock files, configs, datasets) listed by sha256 as resolved
            dependencies, named relative to ``root``.
        started: start time (UTC, ISO 8601); default now.
        finished: end time; default now.
        exit_status: the command's exit status, when it was run by ``truestar attest provenance``.

    Returns:
        The predicate dict.
    """
    from .envelope import _subject_name, file_sha256
    from .. import __version__
    src, b = source(root), builder()
    deps: List[Dict[str, Any]] = []
    if src["commit"]:
        uri = f"git+{src['repository']}" + (f"@{src['ref']}" if src["ref"] else "") if src["repository"] else None
        dep: Dict[str, Any] = {"digest": {"gitCommit": src["commit"]}}
        if uri:
            dep["uri"] = uri
        deps.append(dep)
    for m in materials:
        deps.append({"name": _subject_name(m, root), "digest": {"sha256": file_sha256(m)}})
    for name, ver in _package_versions().items():
        if ver is not None:
            deps.append({"uri": f"pkg:pypi/{name}@{ver}", "name": name})
    ext: Dict[str, Any] = {"command": list(command), "source": src}
    if b["workflow"]:
        ext["workflow"] = b["workflow"]
    internal = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
                "truestar_switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith("TRUESTAR_")}}
    if exit_status is not None:
        internal["exit_status"] = exit_status
    meta: Dict[str, Any] = {"startedOn": started or _now(), "finishedOn": finished or _now()}
    if b["invocation"]:
        meta["invocationId"] = b["invocation"]
    return {"buildDefinition": {"buildType": BUILD_TYPE, "externalParameters": ext,
                                "internalParameters": internal, "resolvedDependencies": deps},
            "runDetails": {"builder": {"id": b["id"], "version": {"truestar": __version__}}, "metadata": meta}}


def check_predicate(pred: Any) -> Optional[str]:
    """Why a build record does not hold together, or None.

    The layout's required fields must be present (buildType, externalParameters, builder id). For
    Truestar's build type the command must be a list of strings, and the source commit must be the
    gitCommit of a resolved dependency.

    Args:
        pred: the predicate.

    Returns:
        The reason, or None.
    """
    if not isinstance(pred, dict):
        return "the build record is not an object"
    bd, rd = pred.get("buildDefinition"), pred.get("runDetails")
    if not isinstance(bd, dict) or not isinstance(rd, dict):
        return "the build record needs buildDefinition and runDetails"
    if not isinstance(bd.get("buildType"), str) or not isinstance(bd.get("externalParameters"), dict):
        return "the build record needs buildDefinition.buildType and externalParameters"
    if not isinstance((rd.get("builder") or {}).get("id"), str):
        return "the build record needs runDetails.builder.id"
    if bd["buildType"] != BUILD_TYPE:
        return None
    ext = bd["externalParameters"]
    cmd = ext.get("command")
    if not isinstance(cmd, list) or not all(isinstance(c, str) for c in cmd):
        return "the command of a Truestar build record must be a list of strings"
    commit = (ext.get("source") or {}).get("commit")
    if commit:
        commits = [(d.get("digest") or {}).get("gitCommit") for d in bd.get("resolvedDependencies") or []
                   if isinstance(d, dict)]
        if commit not in commits:
            return f"the source commit {str(commit)[:12]} is not a resolved dependency of the build record"
    return None


def statement(artifacts: Sequence[str], command: Sequence[str], root: str, materials: Sequence[str] = (),
              **times: Any) -> Dict[str, Any]:
    """The unsigned in-toto statement of a build record: the artifacts by sha256 as subjects.

    Args:
        artifacts: the produced files.
        command: the command line.
        root: the source checkout; subject names are relative to it.
        materials: input files listed as resolved dependencies.
        **times: ``started``, ``finished`` and ``exit_status`` for :func:`predicate`.

    Returns:
        The statement dict.
    """
    from .envelope import PREDICATE_TYPES, STATEMENT_TYPE, AttestError, _subject_name, file_sha256
    if not artifacts:
        raise AttestError("TS2125", "a build record needs at least one --artifact: a statement must say which files "
                                    "it is about")
    subjects = []
    for p in artifacts:
        if not os.path.isfile(p):
            raise AttestError("TS2125", f"artifact {p} is not a file")
        subjects.append({"name": _subject_name(p, root), "digest": {"sha256": file_sha256(p)}})
    return {"_type": STATEMENT_TYPE, "subject": subjects, "predicateType": PREDICATE_TYPES["cirun"],
            "predicate": predicate(command, root, materials, **times)}


def run_and_record(cmd: Sequence[str]) -> Dict[str, Any]:
    """Run a command (inheriting stdout and stderr) and return start, finish and exit status."""
    started = _now()
    rc = subprocess.call(list(cmd)) if cmd else 0
    sys.stdout.flush()
    return {"started": started, "finished": _now(), "exit_status": rc}
