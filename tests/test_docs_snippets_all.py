"""Every Python block in the docs and every example command runs, or is a checked sketch, a GPU block or
a listed skip (scripts/check_docs_snippets.py). One test per item, so a broken snippet names itself.

Slow as a whole (one fresh process per item); the onboarding pages and the tutorials also run in the
fast tier (tests/test_check_docs_snippets.py, tests/test_tutorials.py).
"""

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _runner():
    spec = importlib.util.spec_from_file_location("check_docs_snippets",
                                                  os.path.join(ROOT, "scripts", "check_docs_snippets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _runner()
ITEMS = [it for it in R.collect() if it["kind"] not in ("page", "shell")]   # pages: tests/test_tutorials.py,
#                                                    shell: tests/test_doc_shell_blocks.py


@pytest.mark.slow
@pytest.mark.parametrize("item", [pytest.param(it, id=it["id"]) for it in ITEMS])
def test_docs_item_runs(item):
    r = R.run_item(item, timeout=300.0)
    if r["status"] == "skip" and r.get("category") == "extra":
        pytest.skip(r["reason"])
    last = (r.get("tail", "").strip().splitlines() or [""])[-1][:300]
    assert r["status"] not in ("fail", "timeout"), f"{r['status']}: {r.get('reason') or last}"
