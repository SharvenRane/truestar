"""End to end decode of real quantized folders (GPTQ 4 bit, GPTQ 8 bit, EXL2): Truestar's native
quantized model (truestar.models.from_pretrained with the CompiledExecutor) against each format's own
runtime, for the locked bench pass (bench freeze until then; not run during development).

| side | stack | runs |
|---|---|---|
| truestar | ts venv: from_pretrained(folder, dtype="f16", executor=CompiledExecutor("cuda", "float16")) | every format |
| hf_dequant | ts venv: transformers (sdpa, eager, float16) on the exact dequantized weights (a dense model) | every format |
| gptqmodel | side venv: GPTQModel.load, first backend that loads of TRITON, TORCH_FUSED, TORCH (recorded); ``gptqmodel:NAME`` pins one, so each backend can be its own side | gptq4, gptq8 |
| exllamav2 | side venv: ExLlamaV2 + ExLlamaV2Cache, forward(last_id_only) | exl2 |
| hf_static | ts venv: hf_dequant's model, transformers generate with a static cache, compiled (reduce-overhead) | every format |
| gptqmodel_static | side venv: gptqmodel's model, generate with a static cache as hf_static; ``:NAME`` pins a backend | gptq4, gptq8 |

Each side runs in its own process (``--worker``), so a side may use another venv (``--side-python``):
exllamav2's newest Windows build needs torch 2.9 and gptqmodel needs transformers 5, neither of which
is the ts venv. A side that does not import or load is a row with ``unavailable`` and the reason, never a
silent skip. Processes alternate side by side for ``--rounds`` rounds (the order rotates each round);
each loads the model once and times ``--reps`` runs per batch size.

Per side and batch B (prompt of ``--prompt`` random ids per row, then ``--steps`` greedy steps, all on
the device, CUDA events): prefill ms (the prompt through the cache), decode tokens/s (B * steps / the
decode wall time), peak memory (torch.cuda.max_memory_allocated over that B, weights included) and the
load time. Median over reps, then over rounds.

Correctness gates the verdict: for every batch size, every row's top 1 after the prompt and every
row's whole greedy sequence of ``--steps`` tokens must equal the reference, else the side's row is
``valid: false``. The reference is transformers in float64 on the CPU on the folder's exact dequantization
(truestar.quant.ckpt.dequantize_state_dict, exact against each producer: tests/test_quant_breadth.py);
a model over ``--f64-max-gb`` of float64 weights is compared with the dense float16 side (hf_dequant,
labelled in the row) instead. Truestar's row is also invalid unless every quantized layer passed verdict
(a) against float64 on its first call (truestar.quant.native); its compiled programs are checked against
the float64 interpreter on their first run. ``repeat_bitwise``: first and last timed run gave the same
logits and tokens bit for bit.

Verdict per (format, B): decode tokens/s of Truestar over the best VALID other side; WIN >= 1.15x, TIE
0.95x to 1.15x, LOSS < 0.95x (BRIEF_COMMON_0.3); INVALID when Truestar's own row is. Every verdict is
PROVISIONAL with ``missing_backends`` listed: the sides that did not run here plus the kernels no
Windows build has (gptqmodel Marlin and exllama GPTQ kernels; the Marlin comparison is the AWS Linux leg).
Strong baselines: ``hf_static`` and ``gptqmodel_static`` run transformers with a static KV cache,
through transformers' own generate() with cache_implementation "static" and the forward compiled
(reduce-overhead), or uncompiled with ``--static-mode eager``; the row records which.

    PYTHONPATH=src python scripts/bench_quant_decode.py --model <cache>/quantbench_models/llama2-7b-gptq4 \\
        --format gptq4 --sides truestar,hf_dequant,gptqmodel,exllamav2 \\
        --side-python <cache>/quantbench_venvs/quantside/Scripts/python.exe --out results/quant/decode_gptq4.json

``--smoke``: prompt 8, 2 steps, B 1 and 2, 1 rep, 1 round (proves the setup path, times nothing that
counts). ``--device cpu``: the plumbing on a machine without CUDA (Truestar on the float64 reference
interpreter; GPU only sides are rows marked unavailable).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
SIDES = ("truestar", "hf_dequant", "hf_static", "gptqmodel", "gptqmodel_static", "exllamav2")
FORMATS = ("gptq4", "gptq8", "exl2")
TS_VENV_SIDES = ("truestar", "hf_dequant", "hf_static")
# Kernels the Windows sides cannot have (no Windows CUDA build of them here): every verdict of this script
# is PROVISIONAL until the Linux leg (AWS) times them.
MISSING_ON_WINDOWS = ("gptqmodel Marlin kernel", "gptqmodel exllama v1/v2 GPTQ kernels",
                      "Marlin comparison: AWS Linux leg (bench_quant_breadth --only marlin)")


# ----------------------------------------------------------------------------- shared helpers


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


class _Clock:
    """Wall time of a span: CUDA events on the GPU, perf_counter on the CPU."""

    def __init__(self, dev):
        self.dev = dev

    def mark(self):
        if self.dev == "cuda":
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def ms(self, a, b):
        if self.dev == "cuda":
            torch.cuda.synchronize()
            return a.elapsed_time(b)
        return (b - a) * 1e3


def _config(folder):
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def _is_exl2(folder):
    """An exllamav2 folder (its tensors carry q_groups), whatever config.json says."""
    from safetensors import safe_open
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(folder, fn), "pt") as f:
                if any(k.endswith(".q_groups") for k in f.keys()):
                    return True
    return False


def _state_dict(folder):
    from safetensors.torch import load_file
    sd = {}
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".safetensors"):
            sd.update(load_file(os.path.join(folder, fn)))
    return sd


def _quant_config(folder):
    qc = _config(folder).get("quantization_config") or {}
    if not qc and _is_exl2(folder):
        qc = {"quant_method": "exl2"}
    return qc


# ----------------------------------------------------------------------------- sides (worker processes)


class _Side:
    """One loaded model: ``prefill(ids)`` -> logits of the last position [B, V] and a state;
    ``decode(nxt, state, t)`` -> (logits [B, V], state)."""

    info: dict

    def reset(self, B, cap):
        pass


class _Truestar(_Side):
    def __init__(self, folder, dev, cap):
        sys.path.insert(0, SRC)
        from truestar import models
        from truestar.quant import native as QN
        self.QN = QN
        if dev == "cuda":
            from truestar.compiler import CompiledExecutor
            ex = CompiledExecutor("cuda", "float16")
            self.lm = models.from_pretrained(_truestar_view(folder), dtype="f16", executor=ex)
            self.lm.params = _to(self.lm.params, dev)
        else:   # CPU plumbing check: the float64 reference interpreter on a float32 model
            self.lm = models.from_pretrained(_truestar_view(folder), dtype="f32")
        self.dev = dev
        self.info = {"quant": self.lm.info.quant, "view": os.path.basename(_truestar_view(folder)), "executor": getattr(self.lm.executor, "name", "reference f64"),
                     "quant_findings": [str(i)[:160] for i in getattr(self.lm.info, "quant_issues", [])][:4]}

    def reset(self, B, cap):
        self.cache = _to(self.lm.init_cache(B, cap), self.dev)

    def prefill(self, ids):
        T = ids.shape[1]
        logits, self.cache = self.lm.step(ids, torch.arange(T, device=ids.device), self.cache)
        return logits[:, -1]

    def decode(self, nxt, t):
        logits, self.cache = self.lm.step(nxt, self.pos[t], self.cache)
        return logits[:, -1]

    def plan(self, P, steps, dev):
        self.pos = [torch.tensor([P + t], device=dev) for t in range(steps)]

    def checks(self):
        seen = self.QN._Checked.seen
        return {"verdict_a_layer_checks": len(seen), "verdict_a_all_ok": bool(seen) and all(seen.values()),
                "program_first_run_f64_check": "passed (a mismatch raises ProgramMismatchError)"}


def _to(tree, dev):
    if isinstance(tree, dict):
        return {k: _to(v, dev) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_to(v, dev) for v in tree)
    return tree.to(dev) if isinstance(tree, torch.Tensor) else tree


def _truestar_view(folder):
    """The folder as Truestar's loader takes it. GPTQ folders as they are. An EXL2 folder: config.json
    gains quantization_config {"quant_method": "exl2"} when it lacks one (older exllamav2 conversions
    write none), and a quantized lm_head (exllamav2's head_bits) is stored as its exact dequantization
    in float32 (a code of at most 8 bits times a float16 scale is exact there), because the native
    quantized model keeps the head in float (TS464); the float16 model rounds it once on load, as the
    dense float16 side does. Written once next to the folder (<folder>.tsview); the row records it."""
    if not _is_exl2(folder):
        return _gptq_view(folder)
    view = folder.rstrip("/\\") + ".tsview"
    done = os.path.join(view, ".complete")
    if os.path.exists(done):
        return view
    sys.path.insert(0, SRC)
    from safetensors.torch import save_file
    from truestar.quant import ckpt
    sd = _state_dict(folder)
    head = [k for k in sd if k.startswith("lm_head.") and k != "lm_head.weight"]
    if head:
        w = ckpt.from_exl2(*(sd[f"lm_head.{n}"] for n in ckpt.EXL2_FIELDS[:5])).dequantize()
        for k in head:
            del sd[k]
        sd["lm_head.weight"] = w.to(torch.float32)
        assert torch.equal(sd["lm_head.weight"].double(), w), "EXL2 head not exact in float32"
    os.makedirs(view, exist_ok=True)
    cfg = _config(folder)
    cfg.setdefault("quantization_config", {"quant_method": "exl2"})
    cfg.setdefault("torch_dtype", "float16")
    with open(os.path.join(view, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(view, "model.safetensors"),
              metadata={"format": "pt", "note": "Truestar view: lm_head exact dequantization, float32" if head else "copy"})
    open(done, "w").close()
    return view


def _gptq_view(folder):
    """A GPTQ folder without the all zero biases AutoGPTQ exporters store for every quantized linear
    (TheBloke's folders; a model without linear biases refuses them, TS1393, 12-02 G14 smoke). Dropping a
    zero bias changes no value. Nonzero biases (Qwen2's q, k, v) stay. Written once as <folder>.tsview."""
    from safetensors import safe_open
    zero = []
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(folder, fn), "pt") as f:
                names = set(f.keys())
                for k in names:
                    if k.endswith(".bias") and k[: -len(".bias")] + ".qweight" in names and not bool(f.get_tensor(k).any()):
                        zero.append(k)
    if not zero:
        return folder
    view = folder.rstrip("/\\") + ".tsview"
    if os.path.exists(os.path.join(view, ".complete")):
        return view
    from safetensors.torch import save_file
    sd = _state_dict(folder)
    for k in zero:
        del sd[k]
    os.makedirs(view, exist_ok=True)
    with open(os.path.join(view, "config.json"), "w", encoding="utf-8") as f:
        json.dump(_config(folder), f, indent=1)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(view, "model.safetensors"),
              metadata={"format": "pt", "note": f"Truestar view: {len(zero)} all zero GPTQ biases dropped"})
    open(os.path.join(view, ".complete"), "w").close()
    return view


def _hf_model_dequant(folder, dtype, dev):
    """transformers' model of the folder's config with the exact dequantized weights in `dtype`."""
    sys.path.insert(0, SRC)
    import transformers
    from truestar.quant import ckpt
    sd, _ = ckpt.dequantize_state_dict(_state_dict(folder), _quant_config(folder), dtype=dtype)
    cfg = transformers.AutoConfig.from_pretrained(folder)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    with torch.device(dev):
        try:        # transformers 5 spells it dtype, 4.x torch_dtype
            m = transformers.AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa")
        except TypeError:
            m = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa")
    m = m.to(dtype)
    # GPTQ exporters (AutoGPTQ, TheBloke's folders) store an all zero bias for every linear and the rotary
    # inv_freq buffers; a model without those biases drops the zero ones, a nonzero one stays an error
    have = set(m.state_dict())
    for k in [k for k in sd if k not in have]:
        if k.endswith("rotary_emb.inv_freq") or (k.endswith(".bias") and not bool(sd[k].any())):
            del sd[k]
    res = m.load_state_dict(sd, strict=False)
    tied = getattr(cfg, "tie_word_embeddings", False)
    missing = [k for k in res.missing_keys if "rotary" not in k and not (tied and k == "lm_head.weight")]
    if tied and hasattr(m, "tie_weights"):
        m.tie_weights()
    if missing or res.unexpected_keys:
        raise RuntimeError(f"dequantized weights do not match transformers' model: missing {missing[:6]}, "
                           f"unexpected {list(res.unexpected_keys)[:6]}")
    return m.eval()


class _HFLoop(_Side):
    """A transformers causal LM decoded through its own past_key_values (DynamicCache), eager."""

    def prefill(self, ids):
        out = self.m(input_ids=ids, use_cache=True)
        self.pkv = out.past_key_values
        return out.logits[:, -1]

    def decode(self, nxt, t):
        out = self.m(input_ids=nxt, past_key_values=self.pkv, use_cache=True)
        self.pkv = out.past_key_values
        return out.logits[:, -1]

    def plan(self, P, steps, dev):
        pass


class _HFDequant(_HFLoop):
    def __init__(self, folder, dev, cap):
        import transformers
        self.m = _hf_model_dequant(folder, torch.float16 if dev == "cuda" else torch.float32, dev)
        self.info = {"transformers": transformers.__version__, "attn": "sdpa", "weights": "dense float16 "
                     "(exact dequantization rounded once)"}


class _GPTQModel(_HFLoop):
    BACKENDS = ("TRITON", "TORCH_FUSED", "TORCH")

    def __init__(self, folder, dev, cap, backends=None):
        if dev != "cuda":
            raise RuntimeError("gptqmodel side runs on CUDA only")
        import gptqmodel
        from gptqmodel import BACKEND, GPTQModel
        errs = []
        for be in backends or self.BACKENDS:
            if not hasattr(BACKEND, be):
                continue
            try:
                g = GPTQModel.load(folder, device="cuda:0", backend=getattr(BACKEND, be))
                break
            except Exception as e:   # noqa: BLE001  (this backend is not built or not usable here)
                errs.append(f"{be}: {type(e).__name__}: {str(e)[:160]}")
        else:
            raise RuntimeError("no gptqmodel backend loads: " + " | ".join(errs))
        self.m = g.model.eval()
        kinds = sorted({type(mod).__name__ for mod in self.m.modules() if hasattr(mod, "qweight")})
        if not kinds:
            raise RuntimeError(f"gptqmodel backend {be} loaded no quantized linear")
        self.info = {"gptqmodel": gptqmodel.__version__, "backend": be, "kernels": kinds, "failed_backends": errs}


class _ExLlamaV2(_Side):
    def __init__(self, folder, dev, cap):
        if dev != "cuda":
            raise RuntimeError("exllamav2 side runs on CUDA only")
        import exllamav2
        from exllamav2 import ExLlamaV2, ExLlamaV2Config
        c = ExLlamaV2Config(folder)
        c.max_seq_len = max(cap, 256)
        self.m = ExLlamaV2(c)
        self.m.load()
        self.cfg = c
        self.info = {"exllamav2": getattr(exllamav2, "__version__", "?"),
                     "device_capability": list(torch.cuda.get_device_capability())}

    def reset(self, B, cap):
        from exllamav2 import ExLlamaV2Cache
        if getattr(self, "_shape", None) != (B, cap):
            self.cache = None
            torch.cuda.empty_cache()
            self.cache = ExLlamaV2Cache(self.m, batch_size=B, max_seq_len=cap)
            self._shape = (B, cap)
        self.cache.current_seq_len = 0

    # exllamav2 takes the ids on the CPU (it embeds there and copies the hidden state over), as its own
    # generator feeds them; the sampled token goes back to the host every step, as in that generator
    def prefill(self, ids):
        return self.m.forward(ids.cpu(), self.cache, last_id_only=True)[:, -1]

    def decode(self, nxt, t):
        return self.m.forward(nxt.cpu(), self.cache, last_id_only=True)[:, -1]

    def plan(self, P, steps, dev):
        pass


class _FirstTokenMark:
    """A generate() streamer that marks the clock when the first new token reaches it. generate hands
    it the prompt first, then each new token (already on the host, after the step that made it)."""

    def __init__(self, clk):
        self.clk, self.puts, self.at = clk, 0, None

    def put(self, value):
        self.puts += 1
        if self.puts == 2:
            self.at = self.clk.mark()

    def end(self):
        pass


def _dynamo_counts():
    """torch._dynamo's frame and graph counters for this process, or None without dynamo."""
    try:
        from torch._dynamo.utils import counters
    except Exception:   # noqa: BLE001
        return None
    return {"frames": dict(counters.get("frames", {})), "stats": dict(counters.get("stats", {}))}


class _Static(_Side):
    """A transformers model decoded by its own generate() with a static KV cache (cache_implementation
    "static"), the path transformers documents for fast decode: mode "compile" puts the forward under
    torch.compile(mode="reduce-overhead") (CUDA graphs inside; transformers 5 does this itself for a
    static cache, older versions get it here), mode "eager" keeps the static cache without compile.
    transformers owns the cache (a hand captured graph around transformers 5's static cache baked
    its Python position counters and indexed past the cache). Timing: ONE generate of steps + 1 tokens;
    a streamer marks the device clock when the first new token reaches the host, so prefill = start to
    that mark and decode = that mark to the end, the same call and the same static cache length (two
    generate calls of different lengths would subtract different work and may compile per length). The
    timed call keeps no scores (output_scores copies a [B, V] tensor every step); the first token's logits
    for the correctness gate come from an untimed generate of one token. The row records the timing
    method and torch._dynamo's frame counts after the run (evidence that a compile happened)."""

    def _setup(self, m, dev, cap, mode):
        import transformers
        self.m, self.dev, self.cap, self.want = m, dev, cap, mode
        gc = self.m.generation_config
        gc.cache_implementation = "static"
        major = int(transformers.__version__.split(".")[0])
        self._forward = self.m.forward
        if mode == "compile" and major < 5:
            self.m.forward = torch.compile(self.m.forward, mode="reduce-overhead", fullgraph=True)
            how = "torch.compile reduce-overhead (wrapped here)"
        elif mode == "compile":
            how = "torch.compile reduce-overhead (transformers' own compile of a static cache generate)"
            cc = getattr(gc, "compile_config", None)
            if cc is not None and hasattr(cc, "mode"):
                cc.mode = "reduce-overhead"
        else:
            gc.disable_compile = True
            how = "static cache, eager"
        self.info.update(static_mode=how, compile_error=None, cache="static (transformers generate)")

    def _gen(self, ids, n, scores=False, streamer=None):
        out = self.m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                              min_new_tokens=n, do_sample=False, num_beams=1, pad_token_id=0,
                              eos_token_id=None, output_scores=scores, return_dict_in_generate=True,
                              streamer=streamer)
        return out

    def generate_run(self, ids, steps, clk):
        P = ids.shape[1]
        if self.want == "compile" and not getattr(self, "_tried", False):
            self._tried = True
            try:
                self._gen(ids, 2)
            except Exception as e:   # noqa: BLE001  (no compiler here, or a graph break): eager static, recorded
                self.info["compile_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                self.info["static_mode"] = "static cache, eager (compile failed)"
                self.m.forward = self._forward
                self.m.generation_config.disable_compile = True
        first = self._gen(ids, 1, scores=True).scores[0].float().cpu()     # untimed: the gate's logits
        marks = _FirstTokenMark(clk)
        _sync(self.dev)
        a = clk.mark()
        out = self._gen(ids, steps + 1, streamer=marks)
        c = clk.mark()
        if marks.at is None:
            raise RuntimeError("generate never handed a new token to the streamer; prefill cannot be timed")
        pre, dec = clk.ms(a, marks.at), clk.ms(marks.at, c)
        self.info["timing"] = ("one generate(steps + 1), no scores; prefill = start to the first new token "
                               "(streamer mark), decode = that mark to the end; same static cache length")
        self.info["dynamo"] = _dynamo_counts()
        toks = out.sequences[:, P:P + steps]
        return pre, max(dec, 1e-6), first, toks.cpu()

    def plan(self, P, steps, dev):
        pass


class _HFStatic(_Static):
    def __init__(self, folder, dev, cap, mode="compile"):
        if dev != "cuda":
            raise RuntimeError("the static cache side runs on CUDA only")
        import transformers
        self.info = {"transformers": transformers.__version__, "attn": "sdpa", "weights": "dense float16 "
                     "(exact dequantization rounded once)", "cache": "static"}
        self._setup(_hf_model_dequant(folder, torch.float16, dev), dev, cap, mode)


class _GPTQModelStatic(_Static):
    def __init__(self, folder, dev, cap, backends=None, mode="compile"):
        g = _GPTQModel(folder, dev, cap, backends)
        self.info = dict(g.info, cache="static")
        self._setup(g.m, dev, cap, mode)


WORKERS = {"truestar": _Truestar, "hf_dequant": _HFDequant, "hf_static": _HFStatic, "gptqmodel": _GPTQModel,
           "gptqmodel_static": _GPTQModelStatic, "exllamav2": _ExLlamaV2}


def _make_side(name, folder, dev, cap, static_mode="compile"):
    """`gptqmodel:TORCH_FUSED` (or `gptqmodel_static:TRITON`) pins one gptqmodel backend; a bare name takes
    the side's default."""
    base, _, var = name.partition(":")
    if base == "gptqmodel":
        return _GPTQModel(folder, dev, cap, backends=(var,) if var else None)
    if base == "gptqmodel_static":
        return _GPTQModelStatic(folder, dev, cap, backends=(var,) if var else None, mode=static_mode)
    if base == "hf_static":
        return _HFStatic(folder, dev, cap, mode=static_mode)
    return WORKERS[base](folder, dev, cap)


@torch.no_grad()
def _run(side, ids_all, B, steps, dev):
    """One timed run: (prefill ms, decode ms, last prompt logits [B, V] float32 cpu, tokens [B, steps])."""
    clk = _Clock(dev)
    ids = ids_all[:B].to(dev)
    P = ids.shape[1]
    if hasattr(side, "generate_run"):
        return side.generate_run(ids, steps, clk)
    side.reset(B, P + steps + 1)
    _sync(dev)
    a = clk.mark()
    lg = side.prefill(ids)
    b = clk.mark()
    first = lg
    nxt = lg.argmax(-1, keepdim=True)
    toks = [nxt]
    for t in range(steps):
        lg = side.decode(nxt, t)
        nxt = lg.argmax(-1, keepdim=True)
        toks.append(nxt)
    c = clk.mark()
    pre, dec = clk.ms(a, b), clk.ms(b, c)
    return pre, dec, first.float().cpu(), torch.cat(toks, 1)[:, :steps].cpu()


def worker(a):
    dev = a.device
    ids_all = torch.load(a.ids)
    Bs = [int(b) for b in a.batches.split(",")]
    P = ids_all.shape[1]
    row = {"side": a.worker, "pid": os.getpid(), "python": sys.executable, "torch": torch.__version__}
    try:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
            row["gpu"] = torch.cuda.get_device_name()
        t0 = time.perf_counter()
        side = _make_side(a.worker, a.model, dev, P + a.steps + 1, a.static_mode)
        _sync(dev)
        row["load_s"] = round(time.perf_counter() - t0, 2)
        row["info"] = side.info
        if dev == "cuda":
            row["weights_mib"] = round(torch.cuda.memory_allocated() / 2 ** 20, 1)
    except Exception as e:   # noqa: BLE001  (an unavailable side is a row, not a crash)
        row["unavailable"] = f"{type(e).__name__}: {str(e)[:400]}"
        print("WORKER " + json.dumps(row), flush=True)
        return
    side.plan(P, a.steps, dev)
    per_b = {}
    saved = {}
    for B in Bs:
        try:
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for _ in range(a.warm):
                _run(side, ids_all, B, min(4, a.steps), dev)
            pres, decs, logs = [], [], []
            for _ in range(a.reps):
                pre, dec, lg, tk = _run(side, ids_all, B, a.steps, dev)
                pres.append(pre)
                decs.append(dec)
                logs.append((lg, tk))
            r = {"prefill_ms": statistics.median(pres), "decode_ms": statistics.median(decs),
                 "decode_tok_s": B * a.steps / (statistics.median(decs) / 1e3),
                 "repeat_bitwise": bool(torch.equal(logs[0][0], logs[-1][0]) and torch.equal(logs[0][1], logs[-1][1]))}
            if dev == "cuda":
                r["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            per_b[str(B)] = r
            saved[str(B)] = {"logits": logs[-1][0], "tokens": logs[-1][1]}
        except Exception as e:   # noqa: BLE001
            per_b[str(B)] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
    row["per_batch"] = per_b
    if hasattr(side, "checks"):
        row["checks"] = side.checks()
    if saved:
        torch.save(saved, a.save)
        row["saved"] = a.save
    print("WORKER " + json.dumps(row), flush=True)


# ----------------------------------------------------------------------------- driver


@torch.no_grad()
def reference_f64(folder, ids, steps):
    """transformers in float64 on the CPU on the exact dequantization, every row of `ids`: last prompt
    logits [B, V] and greedy tokens [B, steps] (rows are independent: no padding)."""
    m = _hf_model_dequant(folder, torch.float64, "cpu")
    out = m(input_ids=ids, use_cache=True)
    lg = out.logits[:, -1]
    first = lg.clone()
    pkv, nxt, toks = out.past_key_values, lg.argmax(-1, keepdim=True), []
    for _ in range(steps):
        toks.append(nxt)
        out = m(input_ids=nxt, past_key_values=pkv, use_cache=True)
        pkv, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    return {"logits": first, "tokens": torch.cat(toks, 1)}


def _compare(got, ref):
    """Every row and every step of one batch against the reference's same rows: a side is valid
    only when each row's top 1 after the prompt and each row's whole greedy sequence equal the reference."""
    B, n = got["tokens"].shape
    a, b = got["logits"].double(), ref["logits"][:B].double()
    ta, tb = got["tokens"], ref["tokens"][:B, :n]
    top1 = a.argmax(-1) == b.argmax(-1)
    seq = (ta == tb).all(dim=1)
    first_diff = [None if bool(seq[i]) else int((ta[i] != tb[i]).nonzero()[0]) for i in range(B)]
    rel = ((a - b).norm(dim=-1) / b.norm(dim=-1)).max()
    return {"rows": B, "top1_rows_equal": f"{int(top1.sum())}/{B}", "greedy_rows_equal": f"{int(seq.sum())}/{B}",
            "first_token_difference_per_row": first_diff, "logits_rel_l2_max_row": float(rel),
            "logits_max_abs": float((a - b).abs().max()),
            "bitwise": bool(torch.equal(got["logits"].float(), ref["logits"][:B].float())),
            "valid": bool(top1.all() and seq.all())}


def _n_params(folder):
    c = _config(folder)
    D, I, L, V = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["vocab_size"]
    H, KV = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    hd = c.get("head_dim") or D // H
    return L * (D * H * hd * 2 + D * KV * hd * 2 + 3 * D * I) + 2 * V * D


def _verdict(x):
    return "WIN" if x >= 1.15 else ("TIE" if x >= 0.95 else "LOSS")


def driver(a):
    sides = [s for s in a.sides.split(",") if s]
    bad = [s for s in sides if s.partition(":")[0] not in SIDES]
    if bad:
        raise SystemExit(f"unknown sides {bad}; known {SIDES}")
    Bs = [int(b) for b in a.batches.split(",")]
    cfg = _config(a.model)
    work = tempfile.mkdtemp(prefix="qdec_")
    g = torch.Generator().manual_seed(a.seed)
    ids = torch.randint(min(100, cfg["vocab_size"] // 2), cfg["vocab_size"], (max(Bs), a.prompt), generator=g)
    idf = os.path.join(work, "ids.pt")
    torch.save(ids, idf)
    gpu = torch.cuda.get_device_name() if a.device == "cuda" and torch.cuda.is_available() else a.device
    base = {"bench": "quant_decode", "format": a.format, "model": os.path.basename(a.model.rstrip("/\\")),
            "prompt": a.prompt, "steps": a.steps, "reps": a.reps, "rounds": a.rounds, "gpu": gpu}

    ref, ref_note = None, None
    f64_gb = _n_params(a.model) * 8 / 1e9
    if a.no_f64 or f64_gb > a.f64_max_gb:
        ref_note = (f"no float64 model reference ({f64_gb:.0f} GB of float64 weights > --f64-max-gb {a.f64_max_gb})"
                    if not a.no_f64 else "no float64 model reference (--no-f64)")
    else:
        t0 = time.perf_counter()
        try:
            ref = reference_f64(a.model, ids, a.steps)
            ref_note = f"transformers float64 on the CPU on the exact dequantization ({time.perf_counter() - t0:.0f} s)"
        except Exception as e:   # noqa: BLE001  (e.g. TS464: the folder does not import exactly)
            ref_note = f"no float64 model reference: {type(e).__name__}: {str(e)[:300]}"
    print(f"REFERENCE {ref_note}", flush=True)

    runs = {s: [] for s in sides}
    for r in range(a.rounds):
        order = sides[r % len(sides):] + sides[:r % len(sides)]
        for s in order:
            py = sys.executable if (s in TS_VENV_SIDES or not a.side_python) else a.side_python
            save = os.path.join(work, f"{s.replace(':', '_')}_{r}.pt")
            cmd = [py, "-X", "utf8", os.path.abspath(__file__), "--worker", s, "--model", a.model, "--ids", idf, "--save", save,
                   "--batches", a.batches, "--steps", str(a.steps), "--reps", str(a.reps), "--warm", str(a.warm),
                   "--device", a.device, "--static-mode", a.static_mode]
            env = dict(os.environ)
            if s in TS_VENV_SIDES:
                env["PYTHONPATH"] = os.pathsep.join([SRC] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
            else:
                env.pop("PYTHONPATH", None)
            t0 = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                               timeout=a.worker_timeout)
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("WORKER ")), None)
            if line is None:
                w = {"side": s, "unavailable": f"worker exit {p.returncode}: {(p.stderr or p.stdout)[-600:]}"}
            else:
                w = json.loads(line[len("WORKER "):])
            w["wall_s"] = round(time.perf_counter() - t0, 1)
            runs[s].append(w)
            print(f"[round {r}] {s}: " + json.dumps({k: w.get(k) for k in ("load_s", "unavailable", "per_batch")})[:600],
                  flush=True)

    rows = []
    # reference: float64 when it fits, else the dense float16 side on the exact dequantization (labelled)
    dense_ref = None
    if ref is None:
        w = next((w for w in runs.get("hf_dequant", []) if w.get("saved")), None)
        if w:
            dense_ref = torch.load(w["saved"])
            ref_note += "; outputs compared with the dense float16 side (hf_dequant) instead"
    for s in sides:
        ok = [w for w in runs[s] if "unavailable" not in w]
        if not ok:
            rows.append(dict(base, side=s, valid=False,
                             unavailable=runs[s][0].get("unavailable") if runs[s] else "not run"))
            continue
        saved = next((w["saved"] for w in ok if w.get("saved")), None)
        got_all = torch.load(saved) if saved else {}
        checks = ok[0].get("checks", {}) if s == "truestar" else {}
        for B in Bs:
            per = [w["per_batch"].get(str(B), {}) for w in ok]
            good = [p for p in per if "decode_tok_s" in p]
            corr = {"reference": ref_note}
            corr.update(checks)
            got = got_all.get(str(B))
            if got is not None and ref is not None:
                corr.update(_compare(got, ref))
            elif got is not None and dense_ref is not None and str(B) in dense_ref:
                if s == "hf_dequant":
                    corr.update(valid=True, note="this side is the reference (no float64 model fits)")
                else:
                    corr.update(_compare(got, dense_ref[str(B)]))
            else:
                corr.update(valid=False, note="no outputs to compare")
            if s == "truestar" and a.device == "cuda" and not checks.get("verdict_a_all_ok"):
                corr.update(valid=False, note="Truestar's float64 layer checks did not all pass")
            row = dict(base, side=s, B=B, load_s=ok[0].get("load_s"), info=ok[0].get("info"),
                       weights_mib=ok[0].get("weights_mib"), correctness=corr, valid=bool(corr.get("valid")))
            if not good:
                row["error"] = next((p.get("error") for p in per if p.get("error")), "no timed run")
                row["valid"] = False
            else:
                row.update(decode_tok_s=statistics.median(p["decode_tok_s"] for p in good),
                           decode_tok_s_rounds=[round(p["decode_tok_s"], 2) for p in good],
                           prefill_ms=statistics.median(p["prefill_ms"] for p in good),
                           peak_mib=max((p.get("peak_mib") or 0) for p in good) or None,
                           repeat_bitwise=all(p["repeat_bitwise"] for p in good))
            row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            rows.append(row)
    unavailable = [r["side"] for r in rows if "unavailable" in r]
    for B in Bs:
        ts = next((r for r in rows if r["side"] == "truestar" and r.get("B") == B and "decode_tok_s" in r), None)
        timed = [r for r in rows if r["side"] != "truestar" and r.get("B") == B and "decode_tok_s" in r]
        others = [r for r in timed if r["valid"]]
        summ = dict(base, side="SUMMARY", B=B, missing_backends=unavailable + list(MISSING_ON_WINDOWS),
                    invalid_sides=[r["side"] for r in timed if not r["valid"]])
        if ts and not ts["valid"]:
            summ["verdict"] = "INVALID: Truestar's tokens differ from the reference or its checks failed"
        elif ts and others:
            best = max(others, key=lambda r: r["decode_tok_s"])
            sp = ts["decode_tok_s"] / best["decode_tok_s"]
            fastest_pre = min(others, key=lambda r: r["prefill_ms"])
            summ.update(best_other=best["side"], decode_speedup=round(sp, 3),
                        verdict="PROVISIONAL " + _verdict(sp),
                        prefill_speedup=round(fastest_pre["prefill_ms"] / ts["prefill_ms"], 3),
                        prefill_best_other=fastest_pre["side"],
                        peak_ratio=(round(ts["peak_mib"] / best["peak_mib"], 3)
                                    if ts.get("peak_mib") and best.get("peak_mib") else None))
        else:
            summ["verdict"] = "NOT MEASURED: " + ("no Truestar row" if not ts else "no valid other side")
        rows.append(summ)
    for r in rows:
        print(json.dumps(r), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "workers": runs}, f, indent=1)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local quantized folder (GPTQ or EXL2)")
    ap.add_argument("--format", choices=FORMATS, default=None, help="row label (default: from the folder)")
    ap.add_argument("--sides", default="truestar,hf_dequant,gptqmodel,exllamav2")
    ap.add_argument("--side-python", default=None, help="python of the side venv for gptqmodel and exllamav2")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1202)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--f64-max-gb", type=float, default=12.0)
    ap.add_argument("--no-f64", action="store_true")
    ap.add_argument("--worker-timeout", type=int, default=3600)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--static-mode", choices=["compile", "eager"], default="compile",
                    help="static cache sides: transformers generate with a static cache, compiled (reduce-overhead) or eager")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ids", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--save", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    if a.smoke:
        a.prompt, a.steps, a.reps, a.rounds, a.warm = 8, 2, 1, 1, 0
        if a.batches == "1,8":
            a.batches = "1,2"
    if a.format is None:
        qc = _quant_config(a.model)
        a.format = "exl2" if qc.get("quant_method") == "exl2" else f"gptq{qc.get('bits', 4)}"
    if a.out is None:
        raise SystemExit("--out is required")
    return driver(a)


if __name__ == "__main__":
    main()
