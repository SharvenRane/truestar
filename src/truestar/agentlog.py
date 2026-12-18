"""Exact replay of agent runs: an append only log of model calls and tool calls (docs/REPLAY.md).

    from truestar import agentlog
    model = agentlog.EngineModel(TinyLM(config("tiny")), "reference")
    with agentlog.AgentLog.create("run.tslog", model) as log:
        reply = log.model("What is 2+3?", max_tokens=8, seed=7, temperature=0.8)
        out = log.tool("calculator", {"expr": "2+3"}, lambda: b"5")
    agentlog.check("run.tslog", model)                 # every model call rerun here, byte for byte
    agentlog.replay_agent("run.tslog", my_agent, model)  # the agent program itself rerun

A log is JSON lines. The header holds the format, the contract the run was made under (the Truestar
version, the kernel set ID and the effective ID of truestar.kernelset) and the identity of the model
(weights sha256, config, executor, dtype). Every later line is one step:

* a model call: the request (prompt token ids or input tensors, the sampling parameters, the seed)
  and the reply as exact bytes (tokens and float64 logprob bytes, or output tensor bytes);
* a tool call: the tool name, its JSON arguments and its output as exact bytes.

Each step holds the sha256 of its bytes and a chain hash over the header and every step before it,
so an edited byte, a removed step or a reordered step is named at its step (TS2743).

Replay reruns every model call through Truestar and compares the reply bytes; tool outputs come
from the log and are never executed again. The first step whose bytes differ is named (TS2744); in
a program replay, an agent that asks for another call than the log holds is named at that step
(TS2745). A log made under another kernel set, other bit settings or another Truestar version is
refused by name before anything runs (TS2741), and so is another model (TS2742), unless the caller
passes ``compare_anyway`` and reads the differences from the report.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .codes import CodedError

FORMAT = "truestar-agent-log"
VERSION = 1


class AgentLogError(CodedError, ValueError):
    """A log is refused, or a replay diverged; ``code`` is the TS code, ``step`` the step it names.

    Args:
        code: the TS code (TS2740 to TS2745).
        message: what was refused or what differs.
        step: the step index the message names, or None.
    """

    def __init__(self, code: str, message: str, step: Optional[int] = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.step = step


# ------------------------------------------------------------------------------------------ encodings

def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str, step: int) -> bytes:
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except Exception as exc:  # noqa: BLE001 - any decoding failure is a malformed line
        raise AgentLogError("TS2740", f"step {step}: the stored bytes are not base64 ({exc})", step) from None


def _tensor_entry(t) -> Dict[str, Any]:
    import torch

    t = t.detach().contiguous().cpu()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "b64": _b64(raw)}


def _tensor_of(ent: Dict[str, Any]):
    import torch

    dt = getattr(torch, str(ent.get("dtype")), None)
    if not isinstance(dt, torch.dtype):
        raise AgentLogError("TS2740", f"unknown tensor dtype {ent.get('dtype')!r}")
    raw = base64.b64decode(ent["b64"])
    if not raw:
        return torch.empty(ent["shape"], dtype=dt)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dt).reshape(ent["shape"]).clone()


def _tensors_bytes(outs) -> bytes:
    """Output tensors as one byte string: a JSON line of shapes and dtypes, then the raw bytes."""
    import torch

    if isinstance(outs, torch.Tensor):
        outs = (outs,)
    heads, body = [], b""
    for t in outs:
        e = _tensor_entry(t)
        heads.append({"shape": e["shape"], "dtype": e["dtype"]})
        body += base64.b64decode(e["b64"])
    return _canon(heads) + b"\n" + body


def _bytes_tensors(data: bytes):
    import torch

    head, _, body = data.partition(b"\n")
    outs, off = [], 0
    for h in json.loads(head):
        dt = getattr(torch, h["dtype"])
        n = torch.empty(h["shape"], dtype=dt).numel() * torch.empty((), dtype=dt).element_size()
        outs.append(_tensor_of({"shape": h["shape"], "dtype": h["dtype"], "b64": _b64(body[off:off + n])}))
        off += n
    return outs


def _first_byte(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


# --------------------------------------------------------------------------------------------- models

class EngineModel:
    """A Truestar serve engine as the model of an agent log: requests are token prompts with sampling
    parameters and a seed; a reply is the generated token ids, their float64 logprobs and the finish
    reason, stored as exact bytes.

    Args:
        model: the serve TinyLM (its weights and config are the model identity).
        executor: "reference", "cpu" or "cuda" (default "reference"), when ``engine`` is None.
        engine: a serve Engine built on ``model`` to use instead of a new one.
    """

    MAGIC = b"TSAR1"

    def __init__(self, model, executor: str = "reference", engine=None):
        from .serve import Engine, StepRunner

        self.lm = model
        self.engine = engine if engine is not None else Engine(model, runner=StepRunner(model, executor))
        self.executor = self.engine.runner.executor

    def identity(self) -> Dict[str, Any]:
        """The model identity a log header records: weights sha256, config, executor and dtype.

        Returns:
            A JSON safe dict.
        """
        import dataclasses

        h = hashlib.sha256()
        for name, t in self.lm.state_dict().items():
            h.update(name.encode() + b"\0" + base64.b64decode(_tensor_entry(t)["b64"]))
        cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self.lm.c).items()}
        return {"kind": "serve", "weights_sha256": h.hexdigest(), "config": cfg, "executor": self.executor,
                "dtype": str(self.engine.runner.dtype).replace("torch.", "")}

    def request(self, prompt, max_tokens: int = 16, temperature: float = 0.0, top_p: float = 1.0,
                seed: int = 0, stop_ids: Sequence[int] = ()) -> Dict[str, Any]:
        """The JSON request of one model call.

        Args:
            prompt: text (encoded by the engine's tokenizer) or token ids.
            max_tokens: the most tokens to generate.
            temperature: the sampling temperature (0 is greedy).
            top_p: the nucleus mass kept.
            seed: the sampling seed.
            stop_ids: token ids that end the reply.

        Returns:
            The request dict the log stores.
        """
        ids = self.engine.tok.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
        return {"prompt": ids, "max_tokens": int(max_tokens), "temperature": float(temperature),
                "top_p": float(top_p), "seed": int(seed), "stop_ids": [int(t) for t in stop_ids]}

    def call(self, req: Dict[str, Any]) -> bytes:
        """Run one request through the engine.

        Args:
            req: a request from :meth:`request`.

        Returns:
            The reply bytes: tokens as int64, logprobs as float64 (little endian), the finish reason.
        """
        seq = self.engine.generate(list(req["prompt"]), max_tokens=req["max_tokens"],
                                   temperature=req["temperature"], top_p=req["top_p"], seed=req["seed"],
                                   stop_ids=tuple(req["stop_ids"]))
        n = len(seq.out)
        return (self.MAGIC + struct.pack("<I", n) + struct.pack(f"<{n}q", *seq.out)
                + struct.pack(f"<{n}d", *seq.logprobs) + (seq.finish or "").encode())

    def reply(self, data: bytes) -> Dict[str, Any]:
        """Decode reply bytes.

        Args:
            data: bytes from :meth:`call`.

        Returns:
            {"tokens", "logprobs", "finish", "text"}.
        """
        k = len(self.MAGIC)
        if data[:k] != self.MAGIC or len(data) < k + 4:
            raise AgentLogError("TS2740", "the reply bytes are not a serve reply")
        (n,) = struct.unpack_from("<I", data, k)
        toks = list(struct.unpack_from(f"<{n}q", data, k + 4))
        lps = list(struct.unpack_from(f"<{n}d", data, k + 4 + 8 * n))
        finish = data[k + 4 + 16 * n:].decode()
        return {"tokens": toks, "logprobs": lps, "finish": finish,
                "text": self.engine.tok.decode(toks).decode("utf-8", "replace")}

    def where(self, recorded: bytes, here: bytes) -> Dict[str, Any]:
        """Where two replies differ: the first token index, and whether tokens or only logprob bits differ.

        Args:
            recorded: the logged reply bytes.
            here: the replayed reply bytes.

        Returns:
            {"token_index", "what"}.
        """
        try:
            a, b = self.reply(recorded), self.reply(here)
        except AgentLogError:
            return {"token_index": None, "what": "bytes"}
        for i, (p, q) in enumerate(zip(a["tokens"], b["tokens"])):
            if p != q:
                return {"token_index": i, "what": "token"}
        for i, (p, q) in enumerate(zip(a["logprobs"], b["logprobs"])):
            if struct.pack("<d", p) != struct.pack("<d", q):
                return {"token_index": i, "what": "logprob bits"}
        if len(a["tokens"]) != len(b["tokens"]):
            return {"token_index": min(len(a["tokens"]), len(b["tokens"])), "what": "length"}
        return {"token_index": None, "what": "finish reason"}


class ProgramModel:
    """A compiled program (or any Truestar callable on tensors) as the model of an agent log: a
    request is its input tensors as bytes, a reply its output tensors as bytes.

    Args:
        fn: the callable, ``fn(*tensors)`` returning a tensor or a sequence of tensors.
        identity: what names the program and its weights (for example a weights sha256 and the mode);
            recorded in the header and compared before replay.
    """

    def __init__(self, fn: Callable, identity: Dict[str, Any]):
        self.fn = fn
        self._identity = dict(identity, kind=identity.get("kind", "program"))

    def identity(self) -> Dict[str, Any]:
        """The identity given at construction (with ``kind``).

        Returns:
            A JSON safe dict.
        """
        return dict(self._identity)

    def request(self, *inputs) -> Dict[str, Any]:
        """The request of one call: every input tensor as shape, dtype and bytes.

        Args:
            inputs: the input tensors.

        Returns:
            The request dict the log stores.
        """
        return {"inputs": [_tensor_entry(t) for t in inputs]}

    def call(self, req: Dict[str, Any]) -> bytes:
        """Run the program on the request's inputs.

        Args:
            req: a request from :meth:`request`.

        Returns:
            The output tensors as bytes.
        """
        import torch

        with torch.no_grad():
            return _tensors_bytes(self.fn(*[_tensor_of(e) for e in req["inputs"]]))

    def reply(self, data: bytes):
        """Decode reply bytes.

        Args:
            data: bytes from :meth:`call`.

        Returns:
            The output tensor, or a list when there are several.
        """
        outs = _bytes_tensors(data)
        return outs[0] if len(outs) == 1 else outs

    def where(self, recorded: bytes, here: bytes) -> Dict[str, Any]:
        """Where two replies differ: the first output and the first element whose bytes differ.

        Args:
            recorded: the logged reply bytes.
            here: the replayed reply bytes.

        Returns:
            {"output", "element", "what"}.
        """
        try:
            a, b = _bytes_tensors(recorded), _bytes_tensors(here)
        except Exception:  # noqa: BLE001 - unreadable bytes: report the byte offset only
            return {"output": None, "element": None, "what": "bytes"}
        for k, (p, q) in enumerate(zip(a, b)):
            if p.shape != q.shape or p.dtype != q.dtype:
                return {"output": k, "element": None, "what": "shape or dtype"}
            pb, qb = _tensor_entry(p)["b64"], _tensor_entry(q)["b64"]
            if pb != qb:
                size = max(p.element_size(), 1)
                return {"output": k, "element": _first_byte(base64.b64decode(pb), base64.b64decode(qb)) // size,
                        "what": "element bits"}
        return {"output": min(len(a), len(b)), "element": None, "what": "output count"}


def as_model(obj):
    """An agent log model from what a model file returns: an EngineModel, a ProgramModel or any object
    with identity, request, call and reply (refused otherwise, TS2740).

    Args:
        obj: the object.

    Returns:
        A model object.
    """
    if all(hasattr(obj, m) for m in ("identity", "request", "call", "reply")):
        return obj
    raise AgentLogError("TS2740", f"{type(obj).__name__} is not an agent log model: return an EngineModel, a "
                                  "ProgramModel, or an object with identity(), request(), call() and reply()")


# ------------------------------------------------------------------------------------------- contract

def contract() -> Dict[str, Any]:
    """The contract this process runs under: Truestar version, kernel set ID and effective ID.

    Returns:
        {"truestar_version", "kernelset_id", "effective_id", "python"}.
    """
    from . import __version__, kernelset

    rec = kernelset.record()
    return {"truestar_version": __version__, "kernelset_id": rec["id"], "effective_id": rec["effective_id"],
            "python": rec["python"]}


_CONTRACT_NAMES = (("kernelset_id", "kernel set ID"), ("effective_id", "bit settings (effective ID)"),
                   ("truestar_version", "Truestar version"))


def contract_differences(recorded: Dict[str, Any], here: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The contract fields that differ between a log and this process.

    Args:
        recorded: the log header's contract.
        here: :func:`contract`.

    Returns:
        [{"field", "name", "recorded", "here"}] for every field that differs.
    """
    return [{"field": k, "name": name, "recorded": recorded.get(k), "here": here.get(k)}
            for k, name in _CONTRACT_NAMES if recorded.get(k) != here.get(k)]


# --------------------------------------------------------------------------------------------- writer

def _chain(prev: str, entry: Dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "chain"}
    return _sha(prev.encode() + b"\0" + _canon(body))


class AgentLog:
    """The writer: wraps a model, records every model call and tool call, appends one line per step.

    Use :meth:`create`; ``model(...)`` runs a model call through the wrapped model and returns its
    decoded reply; ``tool(name, args, fn)`` runs ``fn()`` once and records its output bytes.

    Args:
        path: the log file.
        model: the model object (:class:`EngineModel`, :class:`ProgramModel` or alike).
        header: the header written as line 0.
    """

    def __init__(self, path: str, model, header: Dict[str, Any]):
        self.path, self.model_obj, self.header = path, model, header
        self.steps = 0
        self.head = _sha(_canon(header))
        self._f = open(path, "w", encoding="utf-8", newline="\n")
        self._f.write(_canon(header).decode() + "\n")
        self._f.flush()

    @classmethod
    def create(cls, path: str, model, meta: Optional[Dict[str, Any]] = None) -> "AgentLog":
        """Start a new log (an existing file is replaced).

        Args:
            path: the log file.
            model: the model object.
            meta: optional JSON data kept in the header (a task id, an agent version).

        Returns:
            The writer; use it as a context manager or call :meth:`close`.
        """
        model = as_model(model)
        header = {"format": FORMAT, "version": VERSION, "contract": contract(), "model": model.identity(),
                  "meta": meta or {}}
        return cls(path, model, header)

    def _append(self, entry: Dict[str, Any]) -> None:
        entry["step"] = self.steps
        entry["chain"] = _chain(self.head, entry)
        self.head = entry["chain"]
        self._f.write(_canon(entry).decode() + "\n")
        self._f.flush()
        self.steps += 1

    def model(self, *args, **kwargs):
        """One model call, run and recorded.

        Args:
            args: the model object's request arguments (a prompt, or input tensors).
            kwargs: its keyword arguments (max_tokens, temperature, top_p, seed, stop_ids).

        Returns:
            The decoded reply.
        """
        req = self.model_obj.request(*args, **kwargs)
        out = self.model_obj.call(req)
        self._append({"kind": "model", "request": req, "output_b64": _b64(out), "sha256": _sha(out)})
        return self.model_obj.reply(out)

    def tool(self, name: str, args: Any, fn: Callable[[], Any]):
        """One tool call: ``fn()`` runs once and its output is recorded as exact bytes.

        Args:
            name: the tool name.
            args: JSON arguments of the call.
            fn: runs the tool and returns bytes or str.

        Returns:
            What ``fn`` returned.
        """
        out = fn()
        text = isinstance(out, str)
        if not text and not isinstance(out, (bytes, bytearray)):
            raise AgentLogError("TS2740", f"tool {name!r} returned {type(out).__name__}; return bytes or str")
        data = out.encode() if text else bytes(out)
        self._append({"kind": "tool", "name": str(name), "args": json.loads(_canon(args)), "text": text,
                      "output_b64": _b64(data), "sha256": _sha(data)})
        return out

    def close(self) -> None:
        """Close the file."""
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# --------------------------------------------------------------------------------------------- reader

def read(path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Read a log and check its integrity.

    Args:
        path: the log file.

    Returns:
        (header, steps), each step with its bytes decoded under ``output``.

    Raises:
        AgentLogError: TS2740 for an unreadable or malformed log, TS2743 for a step whose bytes do not
            match its sha256 or whose chain hash does not follow from the lines before it.
    """
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in f.read().split("\n") if ln.strip()]
    except OSError as exc:
        raise AgentLogError("TS2740", f"cannot read {path}: {exc}") from None
    if not lines:
        raise AgentLogError("TS2740", f"{path} is empty")
    try:
        header = json.loads(lines[0])
    except ValueError:
        raise AgentLogError("TS2740", f"{path}: line 1 is not JSON") from None
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise AgentLogError("TS2740", f"{path} is not a truestar agent log")
    if header.get("version") != VERSION:
        raise AgentLogError("TS2740", f"{path}: log version {header.get('version')!r}, this Truestar reads {VERSION}")
    for key in ("contract", "model"):
        if not isinstance(header.get(key), dict):
            raise AgentLogError("TS2740", f"{path}: the header has no {key}")
    head = _sha(_canon(header))
    steps = []
    for i, line in enumerate(lines[1:]):
        try:
            e = json.loads(line)
        except ValueError:
            raise AgentLogError("TS2740", f"step {i}: line {i + 2} is not JSON", i) from None
        if not isinstance(e, dict) or e.get("step") != i or e.get("kind") not in ("model", "tool"):
            raise AgentLogError("TS2740", f"step {i}: line {i + 2} is not step {i} of kind model or tool", i)
        need = ("request",) if e["kind"] == "model" else ("name", "args", "text")
        for k in need + ("output_b64", "sha256", "chain"):
            if k not in e:
                raise AgentLogError("TS2740", f"step {i}: field {k} is missing", i)
        data = _unb64(e["output_b64"], i)
        if _sha(data) != e["sha256"]:
            raise AgentLogError("TS2743", f"step {i} ({e['kind']}): the stored output bytes do not match their "
                                          "sha256: the log was edited", i)
        if _chain(head, e) != e["chain"]:
            raise AgentLogError("TS2743", f"step {i} ({e['kind']}): the chain hash does not follow from the "
                                          "lines before it: a step was edited, removed or reordered", i)
        head = e["chain"]
        steps.append(dict(e, output=data))
    return header, steps


def digest(path: str) -> Dict[str, Any]:
    """What a certificate records about a log: its file sha256, the last chain hash and the step count.

    Args:
        path: the log file (its integrity is checked first).

    Returns:
        {"agent_log_sha256", "head", "steps"}.
    """
    header, steps = read(path)
    with open(path, "rb") as f:
        file_sha = _sha(f.read())
    return {"agent_log_sha256": file_sha, "head": steps[-1]["chain"] if steps else _sha(_canon(header)),
            "steps": len(steps)}


def _gate(header: Dict[str, Any], model, compare_anyway: bool) -> Tuple[List[Dict[str, Any]], bool]:
    diffs = contract_differences(header["contract"], contract())
    if diffs and not compare_anyway:
        d = diffs[0]
        raise AgentLogError("TS2741", "the log was made under another contract: " + "; ".join(
            f"{x['name']} {str(x['recorded'])[:16]} in the log, {str(x['here'])[:16]} here" for x in diffs)
            + f" ({d['name']} first); replay refused (compare_anyway reports the steps that differ)")
    model_differs = False
    if model is not None:
        want, have = header["model"], model.identity()
        if want != have:
            keys = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
            if not compare_anyway:
                raise AgentLogError("TS2742", "the model here is not the logged model: " + ", ".join(keys)
                                    + " differ; replay refused (compare_anyway reports the steps that differ)")
            model_differs = True
    return diffs, model_differs


def check(path: str, model=None, compare_anyway: bool = False) -> Dict[str, Any]:
    """Check a log and, with a model, replay every model call here and compare the reply bytes.

    Tool outputs are never executed again: their bytes are checked against their sha256 and chain.

    Args:
        path: the log file.
        model: the model object to replay with; None checks integrity and contract only.
        compare_anyway: replay even when the contract or the model differs, and report it.

    Returns:
        {"status": "reproduced", "intact", "divergent" or "tampered", "code", "steps", "model_steps",
        "tool_steps", "first_divergent", "divergent_steps", "contract", "contract_differs",
        "model_differs", "replayed"}.

    Raises:
        AgentLogError: TS2740 malformed log, TS2741 another contract, TS2742 another model.
    """
    base: Dict[str, Any] = {"format": "truestar-agent-log-check", "log": path, "replayed": model is not None}
    try:
        header, steps = read(path)
    except AgentLogError as exc:
        if exc.code != "TS2743":
            raise
        base.update(status="tampered", code="TS2743", message=str(exc).split("\n")[0],
                    first_divergent={"step": exc.step, "code": "TS2743"})
        return base
    model = as_model(model) if model is not None else None
    diffs, model_differs = _gate(header, model, compare_anyway)
    base.update(contract=header["contract"], contract_differs=diffs, model_differs=model_differs,
                steps=len(steps), model_steps=sum(s["kind"] == "model" for s in steps),
                tool_steps=sum(s["kind"] == "tool" for s in steps), first_divergent=None, divergent_steps=0)
    if model is None:
        base.update(status="intact", code="TS2746")
        return base
    for s in steps:
        if s["kind"] != "model":
            continue
        here = model.call(s["request"])
        if here != s["output"]:
            base["divergent_steps"] += 1
            if base["first_divergent"] is None:
                where = model.where(s["output"], here) if hasattr(model, "where") else {}
                base["first_divergent"] = dict({"step": s["step"], "kind": "model", "code": "TS2744",
                                                "byte": _first_byte(s["output"], here),
                                                "recorded_sha256": s["sha256"], "here_sha256": _sha(here)}, **where)
    base.update(status="divergent" if base["divergent_steps"] else "reproduced",
                code="TS2744" if base["divergent_steps"] else "TS2746")
    return base


# ------------------------------------------------------------------------------------- program replay

class AgentReplay:
    """The replayer the agent program runs against instead of :class:`AgentLog`: the same ``model`` and
    ``tool`` calls, checked step by step against the log. A model call is rerun and its reply bytes
    compared (TS2744); a tool call returns the logged output and ``fn`` is never called; a call the log
    does not hold at that step stops the replay (TS2745).

    Args:
        path: the log file.
        model: the model object.
        compare_anyway: replay even when the contract or the model differs.
    """

    def __init__(self, path: str, model, compare_anyway: bool = False):
        self.header, self._steps = read(path)
        self.model_obj = as_model(model)
        self.contract_differs, self.model_differs = _gate(self.header, self.model_obj, compare_anyway)
        self.pos = 0

    def _next(self, kind: str, what: str) -> Dict[str, Any]:
        if self.pos >= len(self._steps):
            raise AgentLogError("TS2745", f"step {self.pos}: the agent made a {kind} call ({what}) after the "
                                          f"{len(self._steps)} logged steps", self.pos)
        s = self._steps[self.pos]
        if s["kind"] != kind:
            raise AgentLogError("TS2745", f"step {self.pos}: the agent made a {kind} call ({what}), the log holds "
                                          f"a {s['kind']} call", self.pos)
        self.pos += 1
        return s

    def model(self, *args, **kwargs):
        """One model call, rerun here and compared with the log.

        Args:
            args: the request arguments, as for :meth:`AgentLog.model`.
            kwargs: the keyword arguments.

        Returns:
            The decoded reply (the same as the logged one when it reproduces).
        """
        req = self.model_obj.request(*args, **kwargs)
        s = self._next("model", "request sha256 " + _sha(_canon(req))[:12])
        if _canon(req) != _canon(s["request"]):
            keys = sorted(k for k in set(req) | set(s["request"]) if req.get(k) != s["request"].get(k))
            raise AgentLogError("TS2745", f"step {s['step']}: the agent sent another model request than the log "
                                          f"holds ({', '.join(keys)} differ)", s["step"])
        here = self.model_obj.call(req)
        if here != s["output"]:
            where = self.model_obj.where(s["output"], here) if hasattr(self.model_obj, "where") else {}
            raise AgentLogError("TS2744", f"step {s['step']}: the model reply differs from the log at byte "
                                          f"{_first_byte(s['output'], here)} {where}", s["step"])
        return self.model_obj.reply(here)

    def tool(self, name: str, args: Any, fn: Optional[Callable[[], Any]] = None):
        """One tool call: the logged output is returned and ``fn`` is not called.

        Args:
            name: the tool name.
            args: the JSON arguments.
            fn: the tool (ignored on replay).

        Returns:
            The logged output, bytes or str as it was recorded.
        """
        s = self._next("tool", repr(name))
        if s["name"] != name or _canon(s["args"]) != _canon(args):
            raise AgentLogError("TS2745", f"step {s['step']}: the agent called tool {name!r} with other "
                                          f"arguments than the log ({s['name']!r})", s["step"])
        return s["output"].decode() if s["text"] else s["output"]

    def finish(self) -> None:
        """Refuse when the agent stopped before the last logged step (TS2745)."""
        if self.pos != len(self._steps):
            raise AgentLogError("TS2745", f"step {self.pos}: the agent stopped after {self.pos} of "
                                          f"{len(self._steps)} logged steps", self.pos)


def replay_agent(path: str, agent: Callable[[Any], Any], model, compare_anyway: bool = False) -> Dict[str, Any]:
    """Rerun an agent program against its log: ``agent(session)`` makes the same ``session.model`` and
    ``session.tool`` calls it made when recording.

    Args:
        path: the log file.
        agent: the agent program, called with an :class:`AgentReplay`.
        model: the model object.
        compare_anyway: replay even when the contract or the model differs.

    Returns:
        {"status": "reproduced" or "divergent", "code", "steps", "replayed_steps", "first_divergent",
        "contract_differs", "model_differs", "result"} (``result``: what the agent returned).

    Raises:
        AgentLogError: TS2740, TS2741, TS2742 or TS2743 before the agent runs.
    """
    session = AgentReplay(path, model, compare_anyway)
    out: Dict[str, Any] = {"format": "truestar-agent-replay", "log": path, "steps": len(session._steps),
                           "contract_differs": session.contract_differs, "model_differs": session.model_differs,
                           "first_divergent": None, "result": None}
    try:
        out["result"] = agent(session)
        session.finish()
    except AgentLogError as exc:
        if exc.code not in ("TS2744", "TS2745"):
            raise
        out["first_divergent"] = {"step": exc.step, "code": exc.code, "message": str(exc).split("\n")[0]}
    out["replayed_steps"] = session.pos
    out["status"] = "divergent" if out["first_divergent"] else "reproduced"
    out["code"] = out["first_divergent"]["code"] if out["first_divergent"] else "TS2746"
    return out


# ------------------------------------------------------------------------------------------------ CLI

def load_model_file(path: str):
    """The model a model file names: its ``get_replay_model()``.

    Args:
        path: a Python file defining ``get_replay_model()``.

    Returns:
        A model object.
    """
    import importlib.util
    import sys

    if not os.path.isfile(path):
        raise AgentLogError("TS2740", f"{path} not found")
    name = f"truestar_agentlog_{abs(hash(os.path.abspath(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    if not hasattr(mod, "get_replay_model"):
        raise AgentLogError("TS2740", f"{path} must define get_replay_model()")
    return as_model(mod.get_replay_model())


def run(a) -> int:
    """`truestar agentlog check` (called from truestar.cli): 0 reproduced or intact, 1 divergent or
    tampered, 2 refused (another contract or model, a malformed log)."""
    import contextlib
    import sys

    from .agent import _envelope, dumps, error_to_agent, exception_code

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    try:
        with quiet:
            model = load_model_file(a.model) if a.model else None
            res = check(a.log, model, compare_anyway=a.compare_anyway)
    except Exception as exc:  # noqa: BLE001 - every failure is reported as one document
        code, msg = exception_code(exc)
        if agent:
            d = error_to_agent(code, msg, a.model)
            d["command"] = "agentlog check"
            print(dumps(d))
        else:
            print(f"error [{code}]: {msg}", file=sys.stderr)
        return 2
    rc = 0 if res["status"] in ("reproduced", "intact") else 1
    env = _envelope("ok" if rc == 0 else "divergent", rc)
    env["command"] = "agentlog check"
    env.update(res)
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(env))
    if agent:
        print(dumps(env))
        return rc
    print(f"truestar agentlog check: {res['status'].upper()} ({res['code']})")
    if "steps" in res:
        print(f"  {res['steps']} steps: {res['model_steps']} model calls, {res['tool_steps']} tool calls "
              f"(tool outputs from the log, not executed)")
    for d in res.get("contract_differs") or []:
        print(f"  contract differs (compared anyway): {d['name']}")
    if res.get("model_differs"):
        print("  the model differs from the logged one (compared anyway)")
    fd = res.get("first_divergent")
    if fd:
        print(f"  first divergent step {fd['step']} ({fd['code']})" + (f": {res['message']}" if "message" in res
                                                                     else f", byte {fd.get('byte')}"))
    if not res["replayed"] and res["status"] == "intact":
        print("  no --model given: integrity and contract checked, model calls not rerun")
    return rc
