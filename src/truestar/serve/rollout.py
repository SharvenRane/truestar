"""`truestar serve --rollout`: a rollout sampler for RL whose logprobs equal the trainer's bit for bit.

The server runs the sampler programs of ``onpolicy.PolicyModel`` (the native ``DecoderLM``, compiled on
``CompiledExecutor(device, dtype, policy_invariant=True)``): the same model definition and the same
programs a Truestar trainer scores with (``PolicyModel.score``), so every logprob it returns is bitwise
the trainer's recomputation under the same weights (docs/ONPOLICY.md, Rollout servers).

    GET  /v1/policy     the policy version it holds: {"step", "digest", "synced", "model", "dtype", "device", "vocab"}
    POST /v1/weights    a weight sync, ``onpolicy.wire.pack_delta`` bytes (application/octet-stream): a full
                        sync (``full_delta``) or a delta (``DeltaSender.encode``) made from the weights it holds
    POST /v1/rollouts   {"prompts": [[ids]], "steps", "temperature", "top_k", "top_p", "seed", "chunk", "eos",
                        "row_ids", "expect_digest"} -> {"version": [step, digest], "rollouts": [...]}
    GET  /health

Each rollout carries its prompt and tokens, the float64 logprobs, the packed sampling masks and, for a
routed model, the experts every routed layer chose, as raw bits (``onpolicy.wire.to_json``), and the
policy version that drew it. Refusals (409, never a silent answer):

* TS1831: ``expect_digest`` is not the digest of the weights the server holds (the caller's trainer
  expects another policy: a sync is missing);
* TS1832: a weight sync made from other weights than the server holds, or malformed (nothing was
  written), or one whose result does not hash to the trainer's digest; after that last case the
  server holds no policy and refuses rollouts with TS1832 until a full sync;
* TS1404 (400): an unknown request field.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

import torch

_FIELDS = ("prompts", "steps", "temperature", "top_k", "top_p", "seed", "chunk", "eos", "row_ids", "expect_digest")


class RolloutService:
    """The sampler a rollout server runs: one PolicyModel, its weights and their policy version.

    Args:
        model: a ``truestar.models.DecoderLM`` in the dtype the sampler runs.
        params: its parameter tree (moved to ``device``).
        device: "cpu" (default) or "cuda".
        synced: True when ``params`` are the trainer's starting weights (version step 0 with their
            digest); False holds no policy until a full sync arrives (default True).
        name: the model name reported by /v1/policy.
        executor: optional executor for the PolicyModel (default its policy invariant executor).
    """

    def __init__(self, model, params, device: str = "cpu", synced: bool = True, name: str = "", executor=None):
        from ..onpolicy.programs import PolicyModel
        from ..onpolicy.version import PolicyVersion, param_digest
        self.device = device
        self.params = _to(params, device)
        self.pm = PolicyModel(model, executor=executor, device=device)
        self.model = self.pm.model
        self.name = name
        self.lock = threading.Lock()
        self.version = PolicyVersion(0, param_digest(self.params)) if synced else None
        self.syncs = 0

    def policy(self) -> Dict[str, Any]:
        """The /v1/policy body."""
        v = self.version
        return {"step": None if v is None else int(v.step), "digest": None if v is None else v.digest,
                "synced": v is not None, "model": self.name, "dtype": self.model.dtype, "device": self.device,
                "vocab": int(self.model.vocab), "syncs": self.syncs}

    def sync(self, data: bytes) -> Dict[str, Any]:
        """Apply a weight sync (wire bytes). Returns the /v1/policy body after it.

        Raises:
            TS1832: see the module docstring (PolicyError).
        """
        from ..onpolicy.delta import apply_delta
        from ..onpolicy.version import PolicyError, PolicyVersion, param_digest
        from ..onpolicy.wire import unpack_delta
        d = unpack_delta(data)
        if d.version is not None and d.version.digest != d.digest:
            raise PolicyError("TS1832", f"the sync names version digest {d.version.digest[:12]}... for weights "
                                        f"hashing to {d.digest[:12]}...; nothing was written")
        with self.lock:
            try:
                apply_delta(self.params, d)
            except PolicyError:
                if self.version is not None and param_digest(self.params) != self.version.digest:
                    self.version = None       # written but wrong: hold no policy until a full sync
                raise
            if d.version is not None:
                self.version = d.version
            else:
                step = 0 if (d.base is None or self.version is None) else self.version.step + 1
                self.version = PolicyVersion(step, d.digest)
            self.syncs += 1
            return self.policy()

    def rollouts(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Sample the rollouts a /v1/rollouts body asks for; returns the response body.

        Raises:
            TS1404: an unknown field or a malformed value (ServeError).
            TS1831, TS1832: see the module docstring (PolicyError).
        """
        from ..onpolicy.version import PolicyError
        from ..onpolicy.wire import to_json
        from .engine import ServeError
        for k in body:
            if k not in _FIELDS:
                raise ServeError("TS1404", f"unknown parameter {k!r} (rollouts take {', '.join(_FIELDS)})")
        prompts = body.get("prompts")
        if not isinstance(prompts, list) or not prompts or \
                not all(isinstance(p, list) and p and all(isinstance(t, int) for t in p) for p in prompts):
            raise ServeError("TS1404", "prompts must be a non empty list of non empty lists of token ids")
        vocab = int(self.model.vocab)
        if any(t < 0 or t >= vocab for p in prompts for t in p):
            raise ServeError("TS1404", f"a prompt token id lies outside 0..{vocab - 1}")
        steps = body.get("steps")
        if not isinstance(steps, int) or steps < 1:
            raise ServeError("TS1404", "steps must be an int >= 1")
        row_ids = body.get("row_ids")
        if row_ids is not None and (not isinstance(row_ids, list) or len(row_ids) != len(prompts) or
                                    not all(isinstance(i, int) for i in row_ids)):
            raise ServeError("TS1404", "row_ids must be one int per prompt")
        kw = dict(temperature=float(body.get("temperature", 1.0)), top_k=int(body.get("top_k", 0)),
                  top_p=float(body.get("top_p", 1.0)), seed=int(body.get("seed", 0)), chunk=int(body.get("chunk", 0)),
                  eos=None if body.get("eos") is None else int(body["eos"]))
        with self.lock:
            v = self.version
            if v is None:
                raise PolicyError("TS1832", "the server holds no policy (a failed sync or none yet); push a full sync")
            want = body.get("expect_digest")
            if want is not None and want != v.digest:
                raise PolicyError("TS1831", f"the caller expects weights hashing to {str(want)[:12]}..., the server "
                                            f"holds step {v.step} hashing to {v.digest[:12]}... (a missing sync)")
            rolls = self.pm.generate(self.params, prompts, steps, version=v, row_ids=row_ids, **kw)
        out = []
        for r in rolls:
            out.append({"prompt": [int(t) for t in r.prompt], "tokens": [int(t) for t in r.tokens],
                        "logprobs": to_json(r.logprobs), "masks": to_json(r.masks), "routes": to_json(r.routes),
                        "temperature": r.temperature})
        return {"version": [int(v.step), v.digest], "rollouts": out}


def _to(p, dev):
    """The weights in memory the service owns: syncs write them in place, and a loaded tree's CPU tensors may
    be views of a file mapping (an in place write into one ended the server process with SIGSEGV, 2026-12-15)."""
    if isinstance(p, dict):
        return {k: _to(v, dev) for k, v in p.items()}
    return p.detach().to(dev).clone(memory_format=torch.contiguous_format)


def make_handler(service: RolloutService):
    """The HTTP request handler class of a rollout server bound to ``service``.

    Args:
        service: the RolloutService.
    """
    from ..onpolicy.version import PolicyError
    from .engine import ServeError

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # quiet by default
            pass

        def _send(self, code: int, obj) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _refuse(self, code: int, err) -> None:
            self._send(code, {"error": {"message": str(err), "code": getattr(err, "code", "TS1404")}})

        def do_GET(self):
            if self.path == "/v1/policy":
                self._send(200, service.policy())
            elif self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": {"message": f"no route {self.path}", "code": "TS1404"}})

        def do_POST(self):
            if self.path not in ("/v1/weights", "/v1/rollouts"):
                self._send(404, {"error": {"message": f"no route {self.path}", "code": "TS1404"}})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(n) if n else b""
                if self.path == "/v1/weights":
                    self._send(200, service.sync(data))
                    return
                body = json.loads(data or b"{}")
                if not isinstance(body, dict):
                    raise ServeError("TS1404", "the body must be a JSON object")
                self._send(200, service.rollouts(body))
            except PolicyError as e:
                self._refuse(409, e)
            except ServeError as e:
                self._refuse(400, e)
            except (ValueError, TypeError) as e:
                self._refuse(400, ServeError("TS1404", f"bad request: {e}"))
            except Exception as e:   # a bug: answer with it instead of closing the connection
                import traceback
                traceback.print_exc()
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}", "code": "TS1829"}})

    return Handler


def serve_rollouts(service: RolloutService, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """The HTTP server of a RolloutService (call ``serve_forever`` on it; port 0 picks a free port).

    Args:
        service: the RolloutService.
        host: address to listen on, default "127.0.0.1".
        port: port, default 8000.
    """
    srv = ThreadingHTTPServer((host, port), make_handler(service))
    srv.daemon_threads = True
    return srv


def load_service(model: str, dtype: str = "bf16", device: str = "cpu", synced: bool = True) -> RolloutService:
    """A RolloutService of a Hugging Face checkpoint folder (any native family, Truestar's own loader).

    Args:
        model: a local folder or a Hub id (downloaded with huggingface_hub).
        dtype: "f32", "bf16" or "f16", the dtype the sampler runs, default "bf16".
        device: "cpu" or "cuda".
        synced: True: the folder's weights are policy step 0; False: wait for a full sync.
    """
    import os

    from ..models.loader import from_pretrained
    folder = model
    if not os.path.isdir(model):
        from .pretrained import fetch
        folder = fetch(model)
    lm = from_pretrained(folder, dtype=dtype)
    return RolloutService(lm.model, lm.params, device=device, synced=synced, name=model)


def run(a) -> int:
    """`truestar serve --rollout`: serve rollouts until interrupted. Returns the exit code (2: the model
    cannot be loaded or the executor is unavailable)."""
    import sys
    if not a.model:
        print("truestar serve: --rollout needs --model (a Hugging Face folder or Hub id)", file=sys.stderr)
        return 2
    if a.device == "reference":
        print("truestar serve: --rollout runs on cpu or cuda", file=sys.stderr)
        return 2
    try:
        svc = load_service(a.model, dtype=a.dtype, device=a.device, synced=not a.wait_sync)
    except Exception as exc:   # a load refusal (TS139x), no GPU, no numba
        print(f"truestar serve: {exc}", file=sys.stderr)
        return 2
    srv = serve_rollouts(svc, a.host, a.port)
    v = svc.version
    print(f"truestar serve: rollouts of {a.model} ({a.dtype}) on {a.device}, "
          f"http://{a.host}:{srv.server_address[1]}/v1 policy "
          f"{'unsynced' if v is None else f'step {v.step} digest {v.digest}'}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
