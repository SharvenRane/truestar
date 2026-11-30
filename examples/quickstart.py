"""The first ten minutes: a verified compiled training step, a call to the server, an export (docs/GETTING_STARTED.md).

    python examples/quickstart.py        # CPU, about 30 s; needs numba: pip install "truestar[cpu-kernels]"

Part 1 trains a small classifier. The whole step (forward, backward, clipping, AdamW) is one program,
compiled for the CPU in float32 and checked against Truestar's float64 reference on its first call
before any result is used. Part 2 starts `truestar serve` in this process on a free port (the tiny
preset: random weights built from a config, a byte tokenizer, nothing downloaded), sends one
completion request over HTTP and checks that a second, identical request returns the same bits. Part 3
exports the trained model to a .tsx artifact, which is written only after it verifies, and runs the file in
a runner that has no model class.
"""

import json
import os
import sys
import tempfile
import threading
import urllib.request

import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor

D, H, C, B, STEPS = 16, 64, 4, 32, 30

net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))
TRAINED = {}


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


def batches(steps):
    for i in range(steps):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(B, D, generator=g)
        yield x, x[:, :C].argmax(-1)


def train():
    ex = CompiledExecutor("cpu", "float32")
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor=ex)
    ts, history = truestar.fit(step, step.init(net.init(seed=0)), batches(STEPS))
    TRAINED["p"] = ts.params
    ran = [cp for cp in ex.programs if cp.max_error is not None]
    verified = bool(ran) and all(cp.verified for cp in ran)
    worst = max(cp.max_error for cp in ran) if ran else float("nan")
    print(f"train: {STEPS} compiled steps, loss {history[0].loss:.3f} -> {history[-1].loss:.3f}")
    print(f"train: step program verified against float64 on its first call: {verified} "
          f"(largest error {worst:.1e})")
    return verified and history[-1].loss < history[0].loss


def serve_once():
    from truestar.serve import Engine, StepRunner, TinyLM, config
    from truestar.serve.http import serve

    model = TinyLM(config("tiny"))
    runner = StepRunner(model, "cpu")              # the token step, compiled for the CPU in float32
    eng = Engine(model, runner=runner)
    eng.warmup()                                   # every row count runs once, verified on its first call
    srv = serve(eng, "127.0.0.1", 0)               # port 0: any free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/completions"
    body = {"model": "truestar-tiny", "prompt": "Hello", "max_tokens": 8, "temperature": 0.8, "seed": 7,
            "logprobs": 1}

    def post():
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    try:
        a, b = post(), post()
    finally:
        srv.shutdown()
        eng.stop()
        srv.server_close()
    ca, cb = a["choices"][0], b["choices"][0]
    same = ca["logprobs"] == cb["logprobs"] and ca["text"] == cb["text"]
    print(f"serve: POST /v1/completions -> {len(ca['logprobs']['token_ids'])} tokens, "
          f"finish_reason {ca['finish_reason']}, usage {a['usage']['total_tokens']} tokens")
    print(f"serve: step program verified against float64: {runner.compiled.verified}; "
          f"the same request again gives the same bits: {same}")
    return runner.compiled.verified and same


@truestar.native
def predict(p: net.spec, x: Tensor["B", D]) -> Tensor["B", C]:
    return net(p, x)


def export_once(params):
    from truestar.export import export, load

    path = os.path.join(tempfile.mkdtemp(), "classifier.tsx")
    export(predict, (params, torch.randn(2, D)), path, weights=["p"])   # raises, writing nothing, if it does not verify
    x = torch.randn(5, D)                          # another batch size than the example
    (out,) = load(path)(x)                         # a runner: the file holds the program and the trained weights
    with torch.no_grad():
        want = net(params, x)
    same = bool(torch.allclose(out, want, atol=1e-5))
    print(f"export: verified .tsx written, no torch.export; the runner matches the trained model at batch 5: {same}")
    return same


def main():
    ok = train() and serve_once() and export_once(TRAINED["p"])
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
