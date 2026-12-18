"""Rollout on one GPU, trainer on another: `truestar rlpair --rollout` and `--score` (docs/RL_PAIR.md).

The sampler and the trainer of an RL run often sit on different machines, and may sit on GPUs of two
vendors (not yet run: docs/RL_PAIR.md). The rollout side samples with ``onpolicy.PolicyModel.generate`` on its device and writes
every generated token, its logprob, the sampling mask, the logits the draw used and the policy
digest to one ``.npz`` file (no pickle). The trainer side rebuilds the same policy from the same
seed on its own device, refuses the file when the weights' digest differs (TS1831), recomputes the
logits and logprobs of every generated token in one teacher forced forward, and compares them bit
for bit. It reports the per position KL divergence of the sampler's distribution from the trainer's
over the kept vocabulary, the k1 and k3 estimates over the drawn tokens, and the importance ratios.
``--mode policy`` (the default, the supported path) compiles both sides on
``CompiledExecutor(policy_invariant=True)`` (docs/ONPOLICY.md): the trainer gets the sampler's bits
on the same kind of device. ``--mode eager`` runs the same model source eagerly through PyTorch, the
baseline. ``--mode same_bits`` adds the cross vendor mode (``same_bits=True``, docs/CROSS_VENDOR.md),
which compiles every kernel with round once math; the built in policy is a RoPE decoder whose rotary
tables use cos and sin, evaluated round once since 0.7 (ROADMAP 05-27a, kernel/roundonce.py, for angles
up to 2^24). same_bits runs on GPUs (NVIDIA, AMD) through Triton; on the CPU it is refused (TS1330).
A policy with another op without a round once form is refused before anything compiles (TS1092,
``same_bits_blockers``).

Exit codes of ``--score``: 0 every logit and logprob bitwise equal (KL exactly 0), 1 a difference
(TS1833), 2 a refused or unreadable file.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

FORMAT = "truestar.rlpair.rollout/1"
MODES = ("same_bits", "policy", "eager")
_DT = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}
_INT = {"float32": np.int32, "bfloat16": np.int16, "float16": np.int16}


class RolloutFileError(ValueError):
    """A rollout file that cannot be scored: unreadable, another format, or built for another setup.

    Args:
        code: the TS code (TS023 bad file or arguments, TS1831 the weights differ, TS1092 same_bits
            asked for a policy with an op that has no round once form, TS1330 same_bits on the CPU).
        message: what was refused.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass
class Setup:
    """The demo policy and sampling run both sides rebuild from the file's numbers.

    Args:
        dtype: "float32", "bfloat16" or "float16".
        mode: "policy" (default), "eager" or "same_bits" (GPU only, TS1330 on the CPU).
        rows: prompts in the batch.
        steps: tokens generated after each prompt.
        seed: weights, prompts and draws all derive from it.
        vocab, dim, depth: the Qwen3 style decoder's size.
        temperature, top_k, top_p: the sampling settings.
    """

    dtype: str = "float32"
    mode: str = "policy"
    rows: int = 8
    steps: int = 24
    seed: int = 7
    vocab: int = 1000
    dim: int = 128
    depth: int = 2
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.95

    def validate(self) -> "Setup":
        """Refuse settings no policy can be built from (TS023); returns self."""
        if self.dtype not in _DT:
            raise RolloutFileError("TS023", f"dtype {self.dtype!r}: use float32, bfloat16 or float16")
        if self.mode not in MODES:
            raise RolloutFileError("TS023", f"mode {self.mode!r}: use one of {', '.join(MODES)}")
        for k in ("rows", "steps", "vocab", "dim", "depth"):
            if int(getattr(self, k)) < 1:
                raise RolloutFileError("TS023", f"{k} must be at least 1, got {getattr(self, k)}")
        if self.dim % 64:
            raise RolloutFileError("TS023", f"dim {self.dim} must be a multiple of 64 "
                                            "(heads of 32, one kv head per two)")
        return self

    def as_dict(self) -> Dict[str, Any]:
        """The settings as a plain dict, as the rollout file stores them."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def build_policy(setup: Setup):
    """The decoder and its parameters on the host, from ``setup.seed`` alone (any machine gives the same
    bits; the digest proves it).

    Args:
        setup: the policy settings (dtype, vocab, dim, depth, seed).
    Returns:
        (model, params) with params a nested dict of CPU tensors.
    """
    from .models import build_model, decoder_config
    d = int(setup.dim)
    raw = dict(model_type="qwen3", vocab_size=int(setup.vocab), hidden_size=d, intermediate_size=2 * d,
               num_hidden_layers=int(setup.depth), num_attention_heads=d // 32, num_key_value_heads=max(1, d // 64),
               head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6, rope_theta=10000.0,
               tie_word_embeddings=False)
    model = build_model(decoder_config(raw), _DT[setup.dtype])
    return model, model.init(int(setup.seed))


def prompts_for(setup: Setup) -> List[np.ndarray]:
    """``setup.rows`` prompts of 3 to 17 tokens from a counter based generator (the same on every host).

    Args:
        setup: the settings (rows, vocab, seed).
    """
    g = np.random.default_rng([int(setup.seed) & 0xFFFFFFFF, 1])
    lens = g.integers(3, 18, size=int(setup.rows))
    return [g.integers(0, int(setup.vocab), size=int(n)).astype(np.int64) for n in lens]


def device_info(device: str) -> Dict[str, Any]:
    """Who ran a side: vendor, GPU name, torch and Triton versions, host.

    Args:
        device: "cuda" or "cpu", as the side ran.
    """
    import torch
    info: Dict[str, Any] = {"device": device, "torch": torch.__version__, "host": platform.node(),
                            "python": platform.python_version()}
    if device.startswith("cuda") or device == "rocm":
        info["vendor"] = "AMD" if getattr(torch.version, "hip", None) else "NVIDIA"
        info["gpu"] = torch.cuda.get_device_name(0)
        info["hip" if info["vendor"] == "AMD" else "cuda"] = torch.version.hip or torch.version.cuda
        try:
            import triton
            info["triton"] = triton.__version__
        except ImportError:
            info["triton"] = None
    else:
        info["vendor"] = "CPU"
        info["gpu"] = None
    return info


class _ProgramOnly:
    """An executor that keeps the IR program and compiles nothing (``same_bits_blockers``)."""

    def prepare(self, program):
        """Return a callable that refuses to run: the program is built to be read, not run.

        Args:
            program: the IR program (unused).
        """
        def never(inputs):
            raise RuntimeError("program built for inspection only")
        return never


def round_once_blockers(program) -> List[Dict[str, str]]:
    """The nodes of an IR program whose op has no round once form (same_bits mode cannot compile them).

    An op counts when it is a kernel unary op that round once math neither certifies
    (``kernel.roundonce.FUNCTIONS``) nor computes exactly natively (``NATIVE_EXACT``). Since round once
    cos and sin exist (05-27a) a RoPE decoder has none.
    Nested programs in a node's attributes (control flow bodies) are searched too.

    Args:
        program: a ``truestar.ir`` Program.
    Returns:
        one dict per node: ``op``, ``value`` (the IR value it defines) and ``source``.
    """
    from .ir.core import Program
    from .kernel.ir import UNARY_OPS
    from .kernel.roundonce import FUNCTIONS, NATIVE_EXACT
    bad = set(UNARY_OPS) - set(FUNCTIONS) - set(NATIVE_EXACT)
    out: List[Dict[str, str]] = []

    def visit(prog):
        for n in prog.nodes:
            if n.op in bad:
                out.append({"op": n.op, "value": str(getattr(n.output, "name", n.output)), "source": n.source})
            for v in n.attrs.values():
                for x in (v if isinstance(v, (list, tuple)) else (v,)):
                    if isinstance(x, Program):
                        visit(x)
    visit(program)
    return out


def same_bits_blockers(model) -> Dict[str, List[Dict[str, str]]]:
    """Per onpolicy program of ``model`` (train, step), the ops ``--mode same_bits`` cannot compile.

    Builds the IR of the trainer's and the sampler's programs (no kernel is compiled) and runs
    ``round_once_blockers`` on each. A RoPE decoder lists none (round once cos and sin).

    Args:
        model: a ``truestar.models.DecoderLM``.
    Returns:
        {program name: blockers}, only the programs with at least one.
    """
    from .onpolicy.programs import PolicyModel
    pm = PolicyModel(model, _ProgramOnly())
    found = {}
    for name in ("train", "step"):
        b = round_once_blockers(pm._fn(name).specialize().program)
        if b:
            found[name] = b
    return found


def refuse_same_bits(model) -> None:
    """Refuse ``--mode same_bits`` up front for a policy with an op that has no round once form.

    Args:
        model: the policy (a ``truestar.models.DecoderLM``).
    Raises:
        RolloutFileError: TS1092 naming the ops, the programs and the first IR value of each, and
            pointing to ``--mode policy``.
    """
    found = same_bits_blockers(model)
    if not found:
        return
    ops = sorted({b["op"] for bl in found.values() for b in bl})
    where = "; ".join(f"{name} program: {', '.join(sorted({b['op'] for b in bl}))}, first at %{bl[0]['value']}"
                      for name, bl in found.items())
    raise RolloutFileError(
        "TS1092", f"--mode same_bits cannot compile this policy: it uses {', '.join(ops)}, which have "
                  f"no round once form ({where}); use --mode policy (docs/RL_PAIR.md)")


def _executor(setup: Setup, device: str):
    if setup.mode == "eager":
        return "torch"
    if setup.mode == "same_bits" and device == "cpu":
        raise RolloutFileError("TS1330", "--mode same_bits runs on GPUs (NVIDIA, AMD) through Triton, not on "
                                         "the CPU; use --device cuda, or --mode policy (docs/RL_PAIR.md)")
    from .compiler import CompiledExecutor
    return CompiledExecutor(device, setup.dtype, policy_invariant=True, same_bits=setup.mode == "same_bits")


def _to(p, device: str):
    if isinstance(p, dict):
        return {k: _to(v, device) for k, v in p.items()}
    return p if device == "cpu" else p.to(device)


def _norm_device(device: Optional[str]) -> str:
    import torch
    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "rocm":
        return "cuda"          # torch spells an AMD GPU "cuda"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RolloutFileError("TS023", f"--device {device} requested but no GPU is available here")
    return device


def _dtname(t) -> str:
    return str(t.dtype).replace("torch.", "")


def _bits(t) -> np.ndarray:
    """The raw bits of a logits tensor as integers (no rounding, NaN payloads kept)."""
    import torch
    t = t.detach().contiguous().cpu()
    iv = {"float32": torch.int32, "bfloat16": torch.int16, "float16": torch.int16,
          "float64": torch.int64}[_dtname(t)]
    return t.view(iv).numpy()


def _from_bits(a: np.ndarray, dtype: str):
    import torch
    tv = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16,
          "float64": torch.float64}[dtype]
    return torch.from_numpy(np.ascontiguousarray(a)).view(tv)


def rollout(setup: Setup, device: Optional[str] = None, out: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Sample the demo policy on ``device`` and write the rollout file.

    Args:
        setup: the policy and sampling settings.
        device: "cuda" (an NVIDIA GPU, or the AMD GPU on a ROCm torch), "cpu", or None for the GPU when
            there is one.
        out: the ``.npz`` path to write; None returns the arrays only.
    Returns:
        the arrays written (``meta`` is a JSON string).
    """
    from . import onpolicy as OP
    setup.validate()
    model, params = build_policy(setup)
    if setup.mode == "same_bits":
        refuse_same_bits(model)
    device = _norm_device(device)
    digest = OP.param_digest(params)
    pm = OP.PolicyModel(model, _executor(setup, device), device=device)
    p = _to(params, device)
    prompts = prompts_for(setup)
    kept: Dict[int, List[Any]] = {}
    rolls = pm.generate(p, prompts, int(setup.steps), temperature=setup.temperature, top_k=setup.top_k,
                        top_p=setup.top_p, seed=int(setup.seed), version=OP.PolicyVersion(0, digest),
                        logits_out=kept)
    B, n, V = len(rolls), int(setup.steps), int(setup.vocab)
    plen = np.array([len(x) for x in prompts], dtype=np.int64)
    P = int(plen.max())
    prompt_ids = np.zeros((B, P), dtype=np.int64)
    for b, x in enumerate(prompts):
        prompt_ids[b, :len(x)] = x
    tokens = np.stack([r.tokens for r in rolls])
    logprobs = np.stack([r.logprobs for r in rolls])
    masks = np.stack([OP.pack_mask(np.ones((n, V), bool)) if r.masks is None else r.masks for r in rolls])
    logits = np.stack([np.stack([_bits(t) for t in kept[b]]) for b in range(B)])
    meta = {"format": FORMAT, "setup": setup.as_dict(), "digest": digest, "sampler": device_info(device),
            "truestar": _version(), "logits_dtype": _dtname(kept[0][0])}
    arrs = {"meta": np.array(json.dumps(meta)), "prompt_ids": prompt_ids, "prompt_len": plen, "tokens": tokens,
            "logprobs": logprobs, "masks": masks, "logits_bits": logits}
    if out:
        d = os.path.dirname(os.path.abspath(out))
        os.makedirs(d, exist_ok=True)
        with open(out, "wb") as f:
            np.savez_compressed(f, **arrs)
    return arrs


def _version() -> str:
    from . import __version__
    return __version__


def load(path: str) -> Dict[str, Any]:
    """Read a rollout file without pickle; refuses another format (TS023).

    Args:
        path: the ``.npz`` file ``rollout`` wrote.
    Returns:
        the arrays, with ``meta`` parsed into a dict.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
    except (OSError, ValueError) as exc:
        raise RolloutFileError("TS023", f"cannot read the rollout file {path}: {exc}") from exc
    need = ("meta", "prompt_ids", "prompt_len", "tokens", "logprobs", "masks", "logits_bits")
    miss = [k for k in need if k not in arrs]
    if miss:
        raise RolloutFileError("TS023", f"{path} is not a rollout file: missing {', '.join(miss)}")
    meta = json.loads(str(arrs["meta"]))
    if meta.get("format") != FORMAT:
        raise RolloutFileError("TS023", f"{path} has format {meta.get('format')!r}, expected {FORMAT}")
    arrs["meta"] = meta
    return arrs


@dataclass
class ScoreReport:
    """The trainer side's comparison with the rollout file.

    ``kl_max`` (the largest magnitude) and ``kl_mean`` are the KL divergence KL(sampler || trainer) per
    generated position over the sampler's kept vocabulary; ``k1`` and ``k3`` are the usual estimates over
    the drawn tokens (mean of s - t, mean of exp(t - s) - 1 - (t - s)).

    Args:
        tokens: generated tokens compared.
        logprobs_equal, logits_equal: tokens whose logprob, and whose whole logits row, are bitwise equal.
        max_abs_logprob_diff: the largest logprob gap.
        kl_max, kl_mean, k1, k3, ratio_min, ratio_max: as above.
        sampler, trainer: ``device_info`` of each side.
        setup: the rollout file's settings.
        digest: the policy digest both sides hold.
        worst: the tokens with the largest logprob gaps.
    """

    tokens: int
    logprobs_equal: int
    logits_equal: int
    max_abs_logprob_diff: float
    kl_max: float
    kl_mean: float
    k1: float
    k3: float
    ratio_min: float
    ratio_max: float
    sampler: Dict[str, Any]
    trainer: Dict[str, Any]
    setup: Dict[str, Any]
    digest: str
    worst: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def bitwise(self) -> bool:
        """True when every logits row and every logprob has the sampler's bits."""
        return self.logprobs_equal == self.tokens and self.logits_equal == self.tokens

    @property
    def exit_code(self) -> int:
        """0 when every logit and logprob is bitwise equal and the KL is exactly 0, else 1."""
        return 0 if self.bitwise and self.kl_max == 0.0 else 1

    @property
    def codes(self) -> List[str]:
        """["TS1833"] for a difference, else []."""
        return [] if self.exit_code == 0 else ["TS1833"]

    def as_dict(self) -> Dict[str, Any]:
        """The report as JSON values (non finite floats as strings), the core of the agent document."""
        def num(x):
            return x if isinstance(x, (int, str)) or (isinstance(x, float) and math.isfinite(x)) else str(x)
        return {"status": "identical" if self.exit_code == 0 else "divergent", "exit_code": self.exit_code,
                "codes": self.codes, "tokens": self.tokens, "logprobs_bitwise_equal": self.logprobs_equal,
                "logits_bitwise_equal": self.logits_equal,
                "max_abs_logprob_diff": num(self.max_abs_logprob_diff), "kl_max": num(self.kl_max),
                "kl_mean": num(self.kl_mean), "k1": num(self.k1), "k3": num(self.k3),
                "ratio_min": num(self.ratio_min), "ratio_max": num(self.ratio_max), "digest": self.digest,
                "setup": self.setup, "sampler": self.sampler, "trainer": self.trainer, "worst": self.worst}

    def to_text(self) -> str:
        """The report for people: both devices, the bitwise counts, the KL and the verdict."""
        s, t = self.sampler, self.trainer
        lines = [
            f"rollout: {s.get('vendor')} {s.get('gpu') or s.get('device')} (torch {s.get('torch')}, host {s.get('host')})",
            f"trainer: {t.get('vendor')} {t.get('gpu') or t.get('device')} (torch {t.get('torch')}, host {t.get('host')})",
            f"policy:  {self.setup['dtype']}, mode {self.setup['mode']}, digest {self.digest}",
            f"tokens:  {self.tokens} generated ({self.setup['rows']} rows x {self.setup['steps']})",
            f"logits bitwise equal:   {self.logits_equal} of {self.tokens}",
            f"logprobs bitwise equal: {self.logprobs_equal} of {self.tokens}, max abs diff "
            f"{self.max_abs_logprob_diff:.3e}",
            f"KL(sampler || trainer) per position over the kept vocabulary: max {self.kl_max!r}, mean {self.kl_mean!r}",
            f"k1 {self.k1!r}, k3 {self.k3!r}, importance ratio {self.ratio_min!r} to {self.ratio_max!r}",
        ]
        if self.exit_code == 0:
            lines.append("result: identical, KL exactly 0")
        else:
            lines.append("result: divergent [TS1833]")
            for w in self.worst:
                lines.append(f"  row {w['row']} token {w['step']}: sampler {w['sampler']!r} trainer {w['trainer']!r}")
        return "\n".join(lines)


def score(path_or_arrays, device: Optional[str] = None, top: int = 5) -> ScoreReport:
    """Recompute the trainer's logits and logprobs of every token of a rollout file on ``device``.

    Args:
        path_or_arrays: a rollout file path, or the dict ``rollout`` returned.
        device: as in ``rollout``.
        top: worst tokens to list.
    Raises:
        RolloutFileError: TS023 for a bad file, TS1831 when the rebuilt weights hash differently.
    """
    from . import onpolicy as OP
    from .serve.engine import exp_host, logprobs_rows
    if isinstance(path_or_arrays, (str, os.PathLike)):
        arrs = load(str(path_or_arrays))
    else:
        arrs = dict(path_or_arrays)
        if isinstance(arrs["meta"], np.ndarray):
            arrs["meta"] = json.loads(str(arrs["meta"]))
    meta = arrs["meta"]
    try:
        setup = Setup(**meta["setup"]).validate()
    except TypeError as exc:
        raise RolloutFileError("TS023", f"the rollout file's setup is not readable: {exc}") from exc
    model, params = build_policy(setup)
    if setup.mode == "same_bits":
        refuse_same_bits(model)
    device = _norm_device(device)
    digest = OP.param_digest(params)
    if digest != meta["digest"]:
        raise RolloutFileError("TS1831", f"the rollout was sampled with weights of digest {meta['digest']}, the "
                                         f"trainer's rebuilt weights hash to {digest}")
    B, n, V = int(setup.rows), int(setup.steps), int(setup.vocab)
    tokens, slp = arrs["tokens"], arrs["logprobs"]
    if tokens.shape != (B, n) or slp.shape != (B, n) or arrs["logits_bits"].shape != (B, n, V):
        raise RolloutFileError("TS023", f"array shapes {tokens.shape}, {slp.shape}, {arrs['logits_bits'].shape} "
                                        f"do not match {B} rows of {n} tokens over a vocabulary of {V}")
    plen = arrs["prompt_len"]
    rolls = []
    for b in range(B):
        prompt = arrs["prompt_ids"][b, :int(plen[b])]
        rolls.append(OP.Rollout(prompt, tokens[b], slp[b], arrs["masks"][b], None, OP.PolicyVersion(0, digest),
                                float(setup.temperature) if setup.temperature > 0 else 1.0))
    pm = OP.PolicyModel(model, _executor(setup, device), device=device)
    p = _to(params, device)
    clock = OP.PolicyClock(params, max_lag=0)
    tlp = pm.score(p, rolls, clock=clock)
    rows = [np.concatenate([r.prompt, r.tokens]) for r in rolls]
    tlg = pm.train_logits(p, rows)
    nlp = nlg = 0
    mx = 0.0
    kls: List[float] = []
    d_all: List[float] = []
    worst = []
    temp = rolls[0].temperature
    ldt = meta.get("logits_dtype", "float32")
    for b, r in enumerate(rolls):
        P = len(r.prompt)
        tl = tlg[b][P - 1:P - 1 + n]
        if _dtname(tl) != ldt:
            raise RolloutFileError("TS023", f"the sampler's logits are {ldt}, the trainer's {_dtname(tl)}: "
                                            "build both sides from the same Truestar version")
        tb = _bits(tl)
        sb = arrs["logits_bits"][b]
        nlg += int((tb == sb).all(axis=-1).sum())
        eq = tlp[b].view(np.int64) == r.logprobs.view(np.int64)
        nlp += int(eq.sum())
        d = r.logprobs - tlp[b]
        d_all.extend(d.tolist())
        mx = max(mx, float(np.max(np.abs(d))))
        for j in np.nonzero(~eq)[0][:top]:
            worst.append({"row": b, "step": int(j), "token": int(r.tokens[j]), "sampler": float(r.logprobs[j]),
                          "trainer": float(tlp[b][j])})
        m = OP.unpack_mask(r.masks, V)
        sl = _from_bits(sb, ldt).double().numpy()
        trl = tl.double().numpy()
        if temp != 1.0:
            sl, trl = sl / np.float64(temp), trl / np.float64(temp)
        ls = logprobs_rows(np.where(m, sl, -np.inf))
        lt = logprobs_rows(np.where(m, trl, -np.inf))
        for j in range(n):
            k = m[j]
            ps = exp_host(ls[j][k])
            kls.append(float(np.sum(ps * (ls[j][k] - lt[j][k]))))
    d = np.asarray(d_all, dtype=np.float64)
    ratio = np.exp(-d)
    k3 = float(np.mean(np.expm1(-d) + d))
    worst = sorted(worst, key=lambda w: -abs(w["sampler"] - w["trainer"]))[:top]
    return ScoreReport(tokens=B * n, logprobs_equal=nlp, logits_equal=nlg, max_abs_logprob_diff=mx,
                       kl_max=float(np.max(np.abs(kls))), kl_mean=float(np.mean(kls)), k1=float(np.mean(d)), k3=k3,
                       ratio_min=float(ratio.min()), ratio_max=float(ratio.max()), sampler=meta["sampler"],
                       trainer=device_info(device), setup=setup.as_dict(), digest=digest, worst=worst)


def to_agent(rep: Optional[ScoreReport], *, rollout_meta: Optional[Dict[str, Any]] = None,
             path: Optional[str] = None) -> Dict[str, Any]:
    """The ``--format agent`` document of ``--score`` (a report) or ``--rollout`` (the file's meta).

    Args:
        rep: the trainer side's report, or None for the rollout side.
        rollout_meta: the rollout file's meta, when ``rep`` is None.
        path: the rollout file.
    """
    from .agent import SCHEMA_VERSION, _torch_version
    doc: Dict[str, Any] = {"schema_version": SCHEMA_VERSION, "tool": "truestar", "command": "rlpair",
                           "truestar_version": _version(), "torch_version": _torch_version(),
                           "file": os.path.abspath(path) if path else None}
    if rep is not None:
        doc["role"] = "trainer"
        doc.update(rep.as_dict())
        doc["next_actions"] = [] if rep.exit_code == 0 else [{
            "kind": "use_policy_mode", "command": None,
            "description": "Sample and score with --mode policy on both sides, on the same kind of device "
                           "(CompiledExecutor(policy_invariant=True), docs/ONPOLICY.md), or --mode same_bits "
                           "on both sides for a pair across GPU vendors (docs/RL_PAIR.md)."}]
    else:
        doc.update({"role": "rollout", "status": "written", "exit_code": 0, "codes": [],
                    "digest": rollout_meta["digest"], "setup": rollout_meta["setup"],
                    "sampler": rollout_meta["sampler"], "next_actions": [{
                        "kind": "score", "description": "Score the file on the trainer's device.",
                        "command": f'truestar rlpair --score "{path}" --device cuda'}]})
    return doc


def run_cli(a) -> int:
    """``truestar rlpair --rollout OUT`` or ``--score IN`` (called from truestar.rlpair.run_cli).

    Args:
        a: the parsed command line arguments.
    Returns:
        the exit code: 0 written or identical, 1 a difference (TS1833), 2 refused.
    """
    from .agent import dumps, error_to_agent
    agent = getattr(a, "format", "text") == "agent"
    try:
        if a.rollout:
            setup = Setup(dtype=a.dtype, mode=a.mode, rows=a.rows, steps=a.steps, seed=a.seed)
            arrs = rollout(setup, a.device, a.rollout)
            meta = json.loads(str(arrs["meta"]))
            doc = to_agent(None, rollout_meta=meta, path=a.rollout)
            if agent:
                print(dumps(doc))
            else:
                s = meta["sampler"]
                print(f"rollout written: {a.rollout}\n{setup.rows} rows x {setup.steps} tokens, {setup.dtype}, "
                      f"mode {setup.mode}, digest {meta['digest']}\nsampler: {s.get('vendor')} "
                      f"{s.get('gpu') or s.get('device')} (torch {s.get('torch')})")
            out = doc
            code = 0
        else:
            rep = score(a.score, a.device, top=a.top)
            out = to_agent(rep, path=a.score)
            print(dumps(out) if agent else rep.to_text())
            code = rep.exit_code
    except RolloutFileError as exc:
        msg = str(exc)
        if agent:
            doc = error_to_agent(exc.code, msg)
            doc["command"] = "rlpair"
            print(dumps(doc))
        else:
            print(f"error [{exc.code}]: {msg}", file=sys.stderr)
        return 2
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(out, indent=2, allow_nan=False))
    return code
