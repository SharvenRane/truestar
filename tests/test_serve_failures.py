"""r1 S1: serve failures stay with the request that caused them.

A temperature so small that logits / temperature overflows used to raise IndexError inside step();
the background loop then failed every running and waiting request, never told stream listeners
(an HTTP stream waited forever) and logged nothing.
"""

import json
import logging
import queue
import threading
import urllib.request

import numpy as np
import pytest

pytest.importorskip("numba")

from truestar.serve import engine as E  # noqa: E402
from truestar.serve.check import drive  # noqa: E402
from truestar.serve.engine import Engine, Request, StepRunner, sample  # noqa: E402
from truestar.serve.model import TinyLM, config  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return TinyLM(config("tiny"))


@pytest.fixture(scope="module")
def cpu(model):
    return StepRunner(model, "cpu")


@pytest.mark.parametrize("t", [1e-320, 5e-324, 1e-300, 1e-30])
def test_tiny_temperature_samples_the_top_token(t):
    rs = np.random.RandomState(0)
    lg = rs.randn(300) * 4
    assert sample(lg, t, 1.0, 7, 0) == int(np.argmax(lg))
    assert sample(lg, t, 0.5, 7, 3) == int(np.argmax(lg))


def test_tiny_temperature_request_runs(model, cpu):
    s = drive(Engine(model, runner=cpu), [(0, Request(list(b"abc"), max_tokens=4, temperature=1e-320))])[0]
    g = drive(Engine(model, runner=cpu), [(0, Request(list(b"abc"), max_tokens=4, temperature=0.0))])[0]
    assert s.finish == "length" and s.out == g.out


def test_a_failing_sequence_fails_alone(model, cpu, monkeypatch, caplog):
    real = E.sample

    def bad(logits, temperature, top_p, seed, index):
        if seed == 666:
            raise RuntimeError("planted sampling fault")
        return real(logits, temperature, top_p, seed, index)

    monkeypatch.setattr(E, "sample", bad)
    eng = Engine(model, runner=cpu, max_batch=4)
    got = []
    ok = eng.submit(Request(list(b"good"), max_tokens=5, temperature=0.8, seed=1))
    sick = eng.submit_with(Request(list(b"sick"), max_tokens=5, temperature=0.8, seed=666),
                           lambda s, tok: got.append(tok))
    with caplog.at_level(logging.ERROR, logger="truestar.serve"):
        eng.run_until_idle()
    assert sick.finish == "error" and sick.done.is_set() and got == [None]
    assert "planted sampling fault" in (sick.error or "")
    assert any("planted sampling fault" in r.getMessage() or (r.exc_info and "planted" in str(r.exc_info[1]))
               for r in caplog.records)
    alone = drive(Engine(model, runner=cpu), [(0, Request(list(b"good"), max_tokens=5, temperature=0.8, seed=1))])[0]
    assert ok.finish == "length" and ok.out == alone.out
    assert eng.blocks.available() == model.c.n_blocks and not eng.running


def test_a_failing_listener_fails_only_its_sequence(model, cpu):
    eng = Engine(model, runner=cpu, max_batch=4)

    def boom(s, tok):
        if tok is not None:
            raise ValueError("listener fault")

    ok = eng.submit(Request(list(b"good"), max_tokens=3))
    bad = eng.submit_with(Request(list(b"bad"), max_tokens=3), boom)
    eng.run_until_idle()
    assert bad.finish == "error" and ok.finish == "length" and len(ok.out) == 3
    assert eng.blocks.available() == model.c.n_blocks


class _Broken:
    """A step program that fails on every call."""

    def __init__(self, inner):
        self.inner, self.c, self.executor = inner, inner.c, "broken"

    def pools(self, n):
        return self.inner.pools(n)

    def __call__(self, *a):
        raise RuntimeError("planted step fault")


def test_loop_failure_ends_streams_and_logs(model, cpu, caplog):
    eng = Engine(model, runner=_Broken(cpu))
    events = queue.Queue()
    with caplog.at_level(logging.ERROR, logger="truestar.serve"):
        s = eng.submit_with(Request(list(b"hi"), max_tokens=3), lambda seq, tok: events.put(tok))
        eng.start()
        try:
            assert events.get(timeout=30) is None       # the listener is told the stream ended
            assert s.done.wait(30) and s.finish == "error"
        finally:
            eng.stop()
    assert any(r.exc_info and "planted step fault" in str(r.exc_info[1]) for r in caplog.records)
    assert eng.blocks.available() == model.c.n_blocks and not eng.running and not eng.waiting


def test_http_stream_ends_when_the_step_fails(model, cpu):
    from truestar.serve.http import serve

    eng = Engine(model, runner=_Broken(cpu))
    srv = serve(eng, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/completions"
        body = json.dumps({"prompt": "hi", "max_tokens": 3, "temperature": 0, "stream": True}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
        events = [json.loads(line[6:]) for line in raw.split("\n\n") if line.startswith("data: {")]
        assert events[-1]["choices"][0]["finish_reason"] == "error" and raw.rstrip().endswith("data: [DONE]")
    finally:
        srv.shutdown()
        eng.stop()
        srv.server_close()
