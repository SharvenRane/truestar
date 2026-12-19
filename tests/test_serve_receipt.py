"""Serve receipts (serve/receipt.py, serve/receipt_scope.py, docs/SERVE.md, Receipts): every served request
gets the conditions it ran under and, per condition, the docs/BITS_SCOPE.md verdict with the file it cites;
the scope table in the package cannot drift from the page; a receipt's digest covers its bits relevant fields
only; building receipts changes no logit; ``truestar serve --receipt-diff`` names the condition that
explains a difference."""

import copy
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request

import pytest

pytest.importorskip("numba")

from truestar.serve import receipt_scope as S  # noqa: E402
from truestar.serve.engine import Engine, Request, StepRunner  # noqa: E402
from truestar.serve.model import TinyLM, config  # noqa: E402
from truestar.serve.receipt import ReceiptError, canonical, diff, digest, load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def model():
    return TinyLM(config("tiny"))


@pytest.fixture(scope="module")
def cpu(model):
    return StepRunner(model, "cpu")


# ----------------------------------------------------------------------------- the scope table


def _bits_scope_table():
    """{row label: {column header: cell text}} of the scope table of docs/BITS_SCOPE.md."""
    with open(os.path.join(ROOT, "docs", "BITS_SCOPE.md"), encoding="utf-8") as f:
        text = f.read()
    body = text.split("<!-- scope table -->", 1)[1].split("<!-- end scope table -->", 1)[0]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header == ["what changes", S.CPU, S.NVIDIA, S.CROSS_VENDOR], header
    table = {}
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        assert len(cells) == 4, ln
        table[cells[0]] = dict(zip(header[1:], cells[1:]))
    return table


def _linked_files(cell):
    """Repository relative paths of the markdown links of a cell (links are relative to docs/)."""
    out = set()
    for target in re.findall(r"\]\(([^)#]+)\)", cell):
        out.add(os.path.normpath(os.path.join("docs", target)).replace(os.sep, "/"))
    return out


def test_every_scope_entry_is_its_bits_scope_cell():
    """Each entry's quote is in its cell, its verdict is the quote's own word, every file it cites is a
    link of that cell and exists, and every row of the page is mapped or listed as not used. Fail before:
    there was no scope table in the package."""
    table = _bits_scope_table()
    used = set()
    for cond, (row, cells) in S.SCOPE.items():
        assert row in table, (cond, row)
        used.add(row)
        assert set(cells) == set(S.COLUMNS), cond
        for col, c in cells.items():
            cell = table[row][col]
            assert c["quote"] in cell, (cond, col, c["quote"], cell)
            assert c["verdict"] in S.VERDICTS
            assert S.WORDS[c["verdict"]] in c["quote"], (cond, col)
            others = [w for v, w in S.WORDS.items() if v != c["verdict"]]
            assert not any(w in c["quote"] for w in others), (cond, col, c["quote"])
            if c["verdict"] == S.KEPT:
                assert c["evidence"], (cond, col)          # an identical cell always cites a test or file
            links = _linked_files(cell)
            for path in c["evidence"]:
                assert path in links, (cond, col, path, links)
                assert os.path.isfile(os.path.join(ROOT, path)), path
    assert set(table) == used | set(S.ROWS_NOT_USED), set(table) ^ (used | set(S.ROWS_NOT_USED))
    assert not used & set(S.ROWS_NOT_USED)
    assert set(S.SCOPE) | set(S.NO_ROW) == set(S.CONDITIONS) and not set(S.SCOPE) & set(S.NO_ROW)
    # a condition no row names is never claimed
    for cond in S.NO_ROW:
        assert S.verdict(cond, S.CPU)["verdict"] == S.NOT_MEASURED


def test_a_gpu_condition_on_the_cpu_says_what_the_page_says():
    table = _bits_scope_table()
    for cond in ("gpu_model", "vendor"):
        row, _ = S.SCOPE[cond]
        assert table[row][S.CPU] == "does not apply"
        v = S.verdict(cond, S.CPU)
        assert v["verdict"] == S.DOES_NOT_APPLY and v["quote"] == "does not apply" and v["evidence"] == []
    # cross vendor serving was never measured: every serving state cell says so, and so does the verdict
    assert table[S.ROW_SERVING][S.CROSS_VENDOR] == "not measured"
    assert S.verdict("prefix_cache", S.CROSS_VENDOR)["verdict"] == S.NOT_MEASURED
    # no column: nothing claimed, whatever the row says
    col, why = S.column_of("cuda", "amd", True)
    assert col is None and S.verdict("batch", col, why) == {"verdict": S.NOT_MEASURED, "row": S.ROW_BATCH,
                                                            "column": None, "evidence": [], "quote": None,
                                                            "note": why}
    assert S.column_of("cpu", None, False)[0] is None and S.column_of("reference", None, True)[0] is None
    with pytest.raises(KeyError, match="TS2760"):
        S.verdict("weather", S.CPU)


# ----------------------------------------------------------------------------- receipts on engine results


def _req(prompt=b"The receipt", **kw):
    kw.setdefault("max_tokens", 6)
    kw.setdefault("top_logprobs", 2)
    return Request(list(prompt), **kw)


def test_engine_results_carry_receipts(model, cpu):
    eng = Engine(model, runner=cpu, max_rows=64)
    seq = eng.submit(_req())
    with pytest.raises(ReceiptError) as e:
        seq.receipt()
    assert e.value.code == "TS2766"
    eng.run_until_idle()
    r = seq.receipt()
    assert r == {**eng.receipt(seq), "timing": r["timing"]}
    assert r["schema"] == "truestar.serve_receipt/1" and r["digest"] == digest(r) and load(r)["digest"] == r["digest"]
    c = r["conditions"]
    assert list(c) == list(S.CONDITIONS)
    assert c["executor"] == "cpu" and c["dtype"] == "float32" and c["deterministic"] is True and c["tp_size"] == 1
    assert c["gpu_model"] is None and c["vendor"] is None and len(c["kernel_set"]["id"]) == 64
    assert c["prefix_cache"] == {"enabled": True, "cached_tokens": 0}
    assert c["chunked_prefill"] == {"chunk": None, "prefill_steps": 1}
    assert c["decode_bucket"]["declared"] is None and c["decode_bucket"]["padded_rows"] == [1, 16]
    assert c["batch"] == {"rows_min": 1, "rows_max": 11} and c["table_width"] == [model.c.width]
    assert r["output"]["tokens"] == 6 and r["timing"]["steps"] == 6
    sc = r["scope"]
    assert sc["column"] == "CPU" and sc["reason"] is None
    v = sc["conditions"]
    assert v["prefix_cache"]["verdict"] == "KEPT"
    assert v["prefix_cache"]["evidence"] == ["tests/test_serve_buckets.py", "tests/test_serve.py"]
    assert v["batch"]["verdict"] == "KEPT" and v["batch"]["evidence"] == ["tests/test_cpu_exact_product.py"]
    assert v["gpu_model"]["verdict"] == "DOES_NOT_APPLY" and v["vendor"]["verdict"] == "DOES_NOT_APPLY"
    assert v["tp_size"]["verdict"] == "NOT_MEASURED" and v["tp_size"]["row"] is None
    assert v["kernel_set"]["verdict"] == "NO_PROMISE"
    json.dumps(r)                                          # plain JSON


def test_two_bucket_sizes_give_receipts_whose_diff_keeps_the_bits(model, cpu):
    """The same request alone with power of two padding, and batched with two others in declared buckets
    5 and 16: equal output bits, and the diff names batch and decode_bucket as KEPT with the cited tests."""
    alone = Engine(model, runner=cpu, max_rows=16)
    a = alone.submit(_req())
    alone.run_until_idle()
    batched = Engine(model, runner=cpu, max_rows=16, buckets=(5, 16))
    b = batched.submit(_req())
    for p in (b"other one", b"a third prompt"):
        batched.submit(_req(p, max_tokens=4))
    batched.run_until_idle()
    assert (a.out, a.logprobs, a.top) == (b.out, b.logprobs, b.top)
    ra, rb = a.receipt(), b.receipt()
    assert ra["digest"] != rb["digest"] and ra["output"] == rb["output"]
    assert rb["conditions"]["decode_bucket"]["padded_rows"] == [5, 16]
    d = diff(ra, rb)
    assert d["code"] == "TS2762" and d["same_bits"] and d["comparable"] and d["column"] == "CPU"
    by = {x["condition"]: x for x in d["differences"]}
    assert set(by) == {"batch", "decode_bucket"}, set(by)
    assert by["batch"]["verdict"] == "KEPT" and by["batch"]["row"] == S.ROW_BATCH
    assert by["batch"]["evidence"] == ["tests/test_cpu_exact_product.py"]
    assert by["decode_bucket"]["verdict"] == "KEPT" and "tests/test_serve_buckets.py" in by["decode_bucket"]["evidence"]
    assert d["explained_by"] == []


def _forge(r, **conditions):
    """A copy of receipt r with some conditions replaced, its output digest changed, and resealed."""
    f = copy.deepcopy(r)
    f["conditions"].update(conditions)
    f["output"]["digest"] = "0" * 64
    f["digest"] = digest(f)
    return f


def test_diff_names_the_condition_that_explains_a_difference(model, cpu):
    eng = Engine(model, runner=cpu)
    r = eng.generate(list(b"why differ"), max_tokens=3).receipt()
    other_kernels = _forge(r, kernel_set={**r["conditions"]["kernel_set"], "id": "f" * 64})
    d = diff(r, other_kernels)
    assert d["code"] == "TS2764" and not d["same_bits"] and d["explained_by"] == ["kernel_set"]
    assert d["differences"][0]["verdict"] == "NO_PROMISE" and d["differences"][0]["row"] == S.ROW_RELEASE
    # only a KEPT condition differs, yet the bits differ: the scope row did not hold
    d = diff(r, _forge(r, prefix_cache={"enabled": True, "cached_tokens": 8}))
    assert d["code"] == "TS2763" and d["explained_by"] == [] and d["differences"][0]["verdict"] == "KEPT"
    # CPU against a GPU: different columns, nothing is claimed for any differing condition
    gpu = _forge(r, executor="cuda", vendor="nvidia", gpu_model={"name": "x", "capability": "sm_75"})
    d = diff(r, gpu)
    assert d["code"] == "TS2764" and d["column"] is None
    assert all(x["verdict"] == "NOT_MEASURED" for x in d["differences"])
    # another request: not comparable
    r2 = eng.generate(list(b"why differ!"), max_tokens=3).receipt()
    assert diff(r, r2)["code"] == "TS2765"


def test_digest_covers_conditions_identity_and_output_not_timing(model, cpu):
    r = Engine(model, runner=cpu).generate(list(b"digest"), max_tokens=2).receipt()
    t = copy.deepcopy(r)
    t["timing"] = {"created": 0.0, "seconds": 99.0, "steps": 1000}
    t["scope"] = {"column": None}
    assert digest(t) == r["digest"] and load(t)["digest"] == r["digest"]
    for path in (("conditions", "tp_size"), ("identity", "model"), ("output", "digest")):
        e = copy.deepcopy(r)
        e[path[0]][path[1]] = 2 if path[1] == "tp_size" else "0" * 64
        with pytest.raises(ReceiptError) as err:
            load(e)
        assert err.value.code == "TS2761", path
    for bad in ({"schema": "x"}, {"truestar": {"seed": 1}}, [1, 2]):
        with pytest.raises(ReceiptError) as err:
            load(bad)
        assert err.value.code == "TS2760"
    assert canonical({"b": 1, "a": [1.5]}) == b'{"a":[1.5],"b":1}'


class _Recorder:
    """Wraps a runner; keeps every call's logits bytes."""

    def __init__(self, inner):
        self.inner, self.c, self.executor = inner, inner.c, inner.executor
        self.deterministic, self.device, self.dtype = inner.deterministic, inner.device, inner.dtype
        self.logits = []

    def pools(self, n):
        return self.inner.pools(n)

    def __call__(self, *a):
        lg, kp, vp = self.inner(*a)
        self.logits.append(lg.detach().cpu().numpy().tobytes())
        return lg, kp, vp


def test_receipts_change_no_logit_bit(model, cpu):
    """Two short requests finish while a long one runs on; in one run each short request's receipt is built
    inside the engine loop the moment it finishes. Every step's logits are the same bytes in both runs."""
    def run(with_receipts):
        rec = _Recorder(cpu)
        eng = Engine(model, runner=rec, chunk=4, max_rows=16)
        got = []

        def take(s, tok):
            if tok is None and with_receipts:
                got.append(s.receipt())

        seqs = [eng.submit_with(_req(b"long one here", max_tokens=8), take),
                eng.submit_with(_req(b"short", max_tokens=2), take),
                eng.submit_with(_req(b"mid size", max_tokens=4, temperature=0.8, seed=5), take)]
        eng.run_until_idle()
        return rec.logits, [(s.out, s.logprobs, s.top) for s in seqs], got

    base, out0, none = run(False)
    with_r, out1, got = run(True)
    assert none == [] and len(got) == 3 and all(len(g["digest"]) == 64 for g in got)
    assert with_r == base and out1 == out0


# ----------------------------------------------------------------------------- HTTP and the CLI


def _post(url, body, raw=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
        return data if raw else json.loads(data)


def test_http_responses_carry_receipts_and_the_cli_compares_them(model, cpu, tmp_path):
    from truestar.serve.http import serve

    eng = Engine(model, runner=cpu, max_batch=8, chunk=6)
    srv = serve(eng, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        body = {"prompt": "The receipt", "max_tokens": 6, "temperature": 0, "logprobs": 2}
        out = _post(url + "/v1/completions", body)
        chat = _post(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                    "max_tokens": 3, "temperature": 0})
        raw = _post(url + "/v1/completions", {**body, "stream": True}, raw=True)
    finally:
        srv.shutdown()
        eng.stop()
        srv.server_close()
    r = load(out)
    assert out["truestar"]["receipt"]["digest"] == r["digest"]
    assert load(chat)["conditions"]["chunked_prefill"]["chunk"] == 6
    events = [json.loads(ln[6:]) for ln in raw.decode().split("\n\n") if ln.startswith("data: {")]
    rs = load(events[-1])
    assert rs["output"] == r["output"] and rs["identity"] == r["identity"]
    # the engine alone, no chunking: the same output bits
    alone = Engine(model, runner=cpu, prefix_cache=False).generate("The receipt", max_tokens=6, top_logprobs=2)
    ra = alone.receipt()
    assert ra["output"] == r["output"] and ra["identity"] == r["identity"]

    a_path, b_path = tmp_path / "a.json", tmp_path / "response.json"
    a_path.write_text(json.dumps(ra), encoding="utf-8")
    b_path.write_text(json.dumps(out), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")}
    p = subprocess.run([sys.executable, "-m", "truestar", "serve", "--receipt-diff", str(a_path), str(b_path),
                        "--format", "agent"], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr
    doc = json.loads(p.stdout)
    assert doc["codes"] == ["TS2762"] and doc["status"] == "ok"
    conds = {x["condition"]: x["verdict"] for x in doc["receipt_diff"]["differences"]}
    assert conds.get("chunked_prefill") == "KEPT" and conds.get("prefix_cache") == "KEPT", conds
    # an edited receipt is refused with exit 2
    edited = dict(ra, conditions={**ra["conditions"], "tp_size": 2})
    a_path.write_text(json.dumps(edited), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "truestar", "serve", "--receipt-diff", str(a_path), str(b_path)],
                       capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 2 and "TS2761" in p.stderr
