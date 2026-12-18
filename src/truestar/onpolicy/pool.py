"""The trainer's side of rollout servers (``truestar serve --rollout``): one client per server, and a
pool that pushes every weight sync to all of its servers and splits a batch of prompts over them.

    pool = RolloutPool(["http://gpu0:8000", "http://gpu1:8000"])
    pool.sync(full_delta(sampler_weights, clock.current))       # once
    rolls = pool.rollouts(prompts, 32, temperature=1.0, top_k=50, top_p=0.95, seed=step)
    lps = pm.score(sampler_weights, rolls, clock=clock)           # bitwise equal to [r.logprobs ...]
    d = sender.encode(new_weights, clock.advance(new_weights))    # after the optimizer step
    pool.sync(d)                                                  # only the changed words, to every server

Every rollout request names the digest of the policy the pool last pushed (``expect_digest``), so a
server that missed a sync refuses (TS1831) instead of sampling from other weights; each draw is keyed
by the prompt's index in the whole batch (``row_ids``), so a prompt gets the same tokens whichever
server runs it, and the pool's rollouts equal one server's, bit for bit. A refusal comes back as the
server's coded error: ``PolicyError`` for TS1830 to TS1832, ``RolloutError`` for the rest.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..codes import CodedError
from .delta import Delta
from .programs import Rollout
from .version import PolicyError, PolicyVersion
from .wire import from_json, pack_delta


class RolloutError(CodedError, RuntimeError):
    """A rollout server refused a request with a code outside TS1830 to TS1832: TS1404 (a bad field or
    route; another code from the server is kept at the head of the message).

    Args:
        code: the server's TS code.
        message: the server's message.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class RolloutClient:
    """One rollout server.

    Args:
        url: the server's base URL, "http://host:port" (a trailing "/v1" is accepted).
        timeout: seconds per HTTP request, default 3600.
    """

    def __init__(self, url: str, timeout: float = 3600.0):
        url = url.rstrip("/")
        self.url = url[:-3] if url.endswith("/v1") else url
        self.timeout = timeout

    def _call(self, path: str, data: Optional[bytes] = None, ctype: str = "application/json") -> Dict[str, Any]:
        req = urllib.request.Request(self.url + path, data=data, method="GET" if data is None else "POST")
        if data is not None:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read()).get("error", {})
            except ValueError:
                err = {}
            code, msg = err.get("code", "TS1404"), err.get("message", f"HTTP {e.code} from {self.url}{path}")
            msg = msg.split(": ", 1)[1] if msg.startswith(code + ": ") else msg
            if code == "TS1830":
                raise PolicyError("TS1830", msg) from None
            if code == "TS1831":
                raise PolicyError("TS1831", msg) from None
            if code == "TS1832":
                raise PolicyError("TS1832", msg) from None
            if code == "TS1829":
                raise RolloutError("TS1829", f"the server failed: {msg}") from None
            raise RolloutError("TS1404", msg if code == "TS1404" else f"{code}: {msg}") from None

    def policy(self) -> Dict[str, Any]:
        """The server's /v1/policy body: step, digest, synced, model, dtype, device, vocab, syncs."""
        return self._call("/v1/policy")

    def sync(self, delta: Delta) -> Dict[str, Any]:
        """Push a weight sync; returns the server's policy after it.

        Args:
            delta: from ``DeltaSender.encode`` or ``full_delta``.
        Raises:
            TS1832: the server refused it (PolicyError).
        """
        return self._call("/v1/weights", pack_delta(delta), "application/octet-stream")

    def rollouts(self, prompts: Sequence, steps: int, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 seed: int = 0, chunk: int = 0, eos: Optional[int] = None, row_ids: Optional[Sequence[int]] = None,
                 expect_digest: Optional[str] = None) -> List[Rollout]:
        """Sample ``steps`` tokens after each prompt on this server.

        Args:
            prompts: int token id sequences.
            steps: tokens per rollout.
            temperature, top_k, top_p, seed, chunk, eos: as ``PolicyModel.generate``.
            row_ids: the draw key of each prompt, default 0, 1, ...
            expect_digest: the digest the server must hold, else TS1831.
        Returns:
            one Rollout per prompt, tagged with the server's PolicyVersion.
        """
        body = {"prompts": [[int(t) for t in np.asarray(p).reshape(-1)] for p in prompts], "steps": int(steps),
                "temperature": float(temperature), "top_k": int(top_k), "top_p": float(top_p), "seed": int(seed),
                "chunk": int(chunk), "eos": None if eos is None else int(eos),
                "row_ids": None if row_ids is None else [int(i) for i in row_ids], "expect_digest": expect_digest}
        res = self._call("/v1/rollouts", json.dumps(body).encode())
        v = PolicyVersion(int(res["version"][0]), str(res["version"][1]))
        out = []
        for r in res["rollouts"]:
            out.append(Rollout(np.asarray(r["prompt"], dtype=np.int64), np.asarray(r["tokens"], dtype=np.int64),
                               from_json(r["logprobs"]), from_json(r["masks"]), from_json(r["routes"]), v,
                               float(r["temperature"])))
        return out


class RolloutPool:
    """Several rollout servers behind one trainer.

    Args:
        servers: base URLs or RolloutClient objects.
    """

    def __init__(self, servers: Sequence):
        self.clients = [s if isinstance(s, RolloutClient) else RolloutClient(s) for s in servers]
        if not self.clients:
            raise ValueError("[TS023] a RolloutPool needs at least one server")
        self.digest: Optional[str] = None
        self.bytes_sent = 0

    def adopt(self) -> Dict[str, Any]:
        """Take the policy every server already holds (all must hold the same digest, else TS1831);
        returns that policy. Use it when the servers loaded the trainer's starting weights themselves."""
        ps = [c.policy() for c in self.clients]
        ds = {p["digest"] for p in ps}
        if len(ds) != 1 or None in ds:
            raise PolicyError("TS1831", f"the servers hold different or no policies: {sorted(map(str, ds))}")
        self.digest = ps[0]["digest"]
        return ps[0]

    def sync(self, delta: Delta) -> List[Dict[str, Any]]:
        """Push one weight sync to every server (in parallel); each must end on ``delta.digest``.

        Args:
            delta: from ``DeltaSender.encode`` or ``full_delta``.
        Returns:
            each server's policy after the sync.
        Raises:
            TS1832: a server refused it (PolicyError).
        """
        data = pack_delta(delta)
        with ThreadPoolExecutor(len(self.clients)) as ex:
            res = list(ex.map(lambda c: c._call("/v1/weights", data, "application/octet-stream"), self.clients))
        for c, p in zip(self.clients, res):
            if p["digest"] != delta.digest:
                raise PolicyError("TS1832", f"{c.url} holds {str(p['digest'])[:12]}... after the sync, the trainer "
                                            f"{delta.digest[:12]}...")
        self.digest = delta.digest
        self.bytes_sent += len(data) * len(self.clients)
        return res

    def rollouts(self, prompts: Sequence, steps: int, **kw) -> List[Rollout]:
        """Split ``prompts`` into contiguous parts, one per server, sample them in parallel and return
        the rollouts in prompt order. Each draw is keyed by the prompt's index in ``prompts`` and every
        request expects the last pushed digest.

        Args:
            prompts: int token id sequences.
            steps: tokens per rollout.
            kw: temperature, top_k, top_p, seed, chunk, eos (as ``RolloutClient.rollouts``).
        Returns:
            one Rollout per prompt.
        """
        n, k = len(prompts), len(self.clients)
        cuts = [round(i * n / k) for i in range(k + 1)]
        jobs = [(c, list(range(cuts[i], cuts[i + 1]))) for i, c in enumerate(self.clients) if cuts[i + 1] > cuts[i]]

        def run(job):
            c, idx = job
            return c.rollouts([prompts[i] for i in idx], steps, row_ids=idx, expect_digest=self.digest, **kw)
        with ThreadPoolExecutor(len(jobs)) as ex:
            parts = list(ex.map(run, jobs))
        return [r for part in parts for r in part]
