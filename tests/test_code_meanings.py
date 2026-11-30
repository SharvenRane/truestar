"""Code meanings match the source (docs3, 2026-11-28): a code no command reports says so, numbers in a
meaning follow the constants they describe, and the serve failures that used to share TS1404 or TS1407
carry their own codes (TS1436, TS1437, TS1438)."""

import json
import os
import re
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from truestar.codes import CODES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "truestar")
TABLES = ("codes.py", "code_fixes.py")


def _mentioned():
    seen = set()
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".py") and f not in TABLES:
                with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                    seen |= set(re.findall(r"TS\d{3,4}", fh.read()))
    return seen


def test_a_code_no_source_reports_is_marked_reserved():
    seen = _mentioned()
    silent = sorted(c for c in CODES if c not in seen and "reserved" not in CODES[c][2].lower())
    assert silent == [], f"defined but never reported and not marked reserved: {silent}"


def test_the_tensor_core_k_block_range_follows_the_constants():
    from truestar.kernel import tcexact

    meaning = CODES["TS1332"][2]
    assert f"{tcexact.MIN_KB} to {tcexact.MAX_KB}" in meaning
    assert f"{tcexact.INT8_MIN_KB} to {tcexact.MAX_KB} for int8" in meaning


def test_nonfinite_logits_have_their_own_code():
    from truestar.serve.engine import ServeError, sample

    with pytest.raises(ServeError) as e:
        sample(np.array([np.nan, 1.0, 2.0]), 0.8, 1.0, 7, 0)
    assert e.value.code == "TS1437"


def test_the_serve_check_tells_an_unavailable_executor_from_a_failure():
    from truestar.serve.cli import executor_unavailable

    assert executor_unavailable(ModuleNotFoundError("No module named 'numba'"))
    assert executor_unavailable(RuntimeError("CUDA is not available on this machine"))
    assert not executor_unavailable(ValueError("the step produced 3 outputs, expected 2"))


class _Broken:
    """A step program that fails on every call."""

    def __init__(self, inner):
        self.inner, self.c, self.executor = inner, inner.c, "broken"

    def pools(self, n):
        return self.inner.pools(n)

    def __call__(self, *a):
        raise RuntimeError("planted step fault")


def test_a_request_that_fails_while_running_is_http_500_with_ts1436():
    from truestar.serve import Engine, StepRunner, TinyLM, config
    from truestar.serve.http import serve

    model = TinyLM(config("tiny"))
    eng = Engine(model, runner=_Broken(StepRunner(model, "reference")))
    srv = serve(eng, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/completions"
        body = json.dumps({"prompt": "hi", "max_tokens": 3, "temperature": 0}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=60)
        assert e.value.code == 500
        err = json.loads(e.value.read())["error"]
        assert err["code"] == "TS1436" and "planted step fault" in err["message"]
    finally:
        srv.shutdown()
        eng.stop()
        srv.server_close()
