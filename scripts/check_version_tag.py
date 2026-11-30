"""Fail if __version__ does not match the git tag (when one is present).

Run in CI on tagged builds to catch version drift:
    python scripts/check_version_tag.py

Exit 0 when the tag matches or no tag is present.  Exit 1 when a tag of the
form v* is checked out but __version__ disagrees.
"""

import subprocess, sys, importlib

sys.path.insert(0, "src")
mod = importlib.import_module("truestar")
py_version = mod.__version__

tag = subprocess.run(
    ["git", "describe", "--tags", "--exact-match", "HEAD"],
    capture_output=True, text=True,
).stdout.strip()

if not tag or not tag.startswith("v"):
    print(f"no version tag on HEAD, skipping (python version: {py_version})")
    sys.exit(0)

tag_version = tag.lstrip("v")
if tag_version != py_version:
    print(f"VERSION MISMATCH: tag {tag} -> {tag_version}, python __version__ = {py_version}")
    sys.exit(1)

print(f"version ok: tag {tag}, __version__ = {py_version}")
