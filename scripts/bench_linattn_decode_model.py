"""Token by token decode of imported Mamba 2 SSD and Gated DeltaNet models, with their recurrent
state and KV cache, against transformers' cached generate (docs/LINEAR_ATTENTION.md section 13).

Arms, same weights, same prompt, same device, same process, greedy:

* ``transformers``: ``model.generate`` with its cache (eager; it uses mamba_ssm, causal_conv1d and
  fla kernels when those are installed, and the header says which are);
* ``transformers_compiled``: the same cached loop with ``torch.compile(model, mode="max-autotune")``
  (the baseline's best documented mode; reported as failed with the reason where it does not
  compile, never dropped silently);
* ``truestar_recompute``: the import without a cache, the whole sequence recomputed for every new
  token (all an imported hybrid could do before the state op);
* ``truestar``: ``truestar.ir.hf_cache`` (the prompt once, then one step per token from the states);
* ``truestar_step_kernel`` (``--step-kernel``): the same with the one step kernel of section 11
  switched on (``triton_kernels.STEP_MAX_T = 1``), CUDA only.

Before anything is timed: the Truestar tokens must equal transformers' tokens, and a second decode
must give the same bits. Then every arm is warmed up for ``--warm`` seconds right before each timed
round, the arms run interleaved in a shuffled order, and the report is the median and the spread
over ``--rounds`` of decode time and tokens per second (batch times new tokens over the time of a
whole generate call, prompt included).

    python scripts/bench_linattn_decode_model.py --device cuda --rounds 20 --new 64 --out results/linattn_import/decode_model.json
    python scripts/bench_linattn_decode_model.py --device cpu --dry          # every arm and check once, nothing timed

``--wide`` adds a Mamba 2 and a Qwen3.5 model of a realistic layer width (random weights) to the
small test configs. Needs a transformers with the families (5.24 was measured). Run it on an idle
GPU (on the desktop under tools/gpulock.py).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import random
import statistics
import time

import torch

from truestar import testing_hf as th
from truestar.ir import hf_cache


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _wide(name):
    import transformers
    if name == "mamba2_wide":
        c = transformers.Mamba2Config(vocab_size=4096, hidden_size=768, state_size=128, num_hidden_layers=4, expand=2,
                                      conv_kernel=4, num_heads=24, head_dim=64, n_groups=1, chunk_size=256)
        return transformers.Mamba2ForCausalLM(c)
    if name == "qwen3_5_wide":
        cfg = transformers.AutoConfig.for_model(
            "qwen3_5_text", vocab_size=4096, hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
            num_attention_heads=8, num_key_value_heads=2, head_dim=64, max_position_embeddings=4096,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128, linear_value_head_dim=128,
            linear_conv_kernel_dim=4)
        return transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    raise ValueError(name)


def _build(name):
    torch.manual_seed(0)
    if name.endswith("_wide"):
        model = _wide(name)
    else:
        model = th.build(name, batch=2)[0].model
    model = model.float().eval()
    model.generation_config.eos_token_id = model.config.eos_token_id = None     # no early stop: equal work per arm
    return model


def _transformers(model, new):
    import transformers
    cfg = transformers.GenerationConfig(max_new_tokens=new, do_sample=False, use_cache=True, pad_token_id=0)

    def run(ids):
        with torch.no_grad():
            # the mask given, all ones: without it generate masks every prompt token equal to the pad id
            return model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
    return run


def _transformers_compiled(model, new):
    compiled = torch.compile(model, mode="max-autotune")
    positions = hf_cache.takes_positions(model)

    def run(ids):
        toks = [ids]
        with torch.no_grad():
            kw = {"position_ids": hf_cache.positions(ids, 0)} if positions else {}
            out = compiled(input_ids=ids, use_cache=True, **kw)
            cache, seen = out.cache, ids.shape[1]
            for n in range(new):
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                toks.append(nxt)
                if n + 1 < new:
                    kw = {"position_ids": hf_cache.positions(nxt, seen)} if positions else {}
                    out = compiled(input_ids=nxt, cache=cache, use_cache=True, **kw)
                    seen += 1
        return torch.cat(toks, 1)
    return run


def _recompute(model, ids, device, new):
    from truestar import ir
    from truestar.compiler import compile_program

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return (self.m(input_ids=x, use_cache=False).logits,)
    B, T = torch.export.Dim("B", min=1, max=64), torch.export.Dim("T", min=2, max=4096)
    with hf_cache.symbolic_lengths(model):
        prog = ir.import_module(Logits(copy.deepcopy(model).double().cpu()), (ids.cpu(),),
                                dynamic_shapes=({0: B, 1: T},))
    cp = compile_program(prog, device, "float32")

    def run(x):
        for _ in range(new):
            x = torch.cat([x, cp([x])[0][:, -1].argmax(-1, keepdim=True)], 1)
        return x
    return run


def _truestar(model, ids, device, new):
    dec = hf_cache.import_decoder(copy.deepcopy(model).double().cpu(), ids.cpu()).compile(device, "float32")
    return lambda x: dec.generate(x, new)


def _time(fn, ids, device, warm):
    end = time.perf_counter() + warm
    while time.perf_counter() < end:
        fn(ids)
    _sync(device)
    t0 = time.perf_counter()
    fn(ids)
    _sync(device)
    return time.perf_counter() - t0


def _case(name, args):
    device = args.device
    model = _build(name).to(device)
    vocab = model.config.vocab_size
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, vocab, (args.batch, args.prompt), generator=g).to(device)
    example = torch.randint(0, vocab, (2, max(args.prompt, 6)), generator=g)
    arms, notes = {}, {}
    arms["transformers"] = _transformers(model, args.new)
    want = arms["transformers"](ids)
    builders = {"truestar": lambda: _truestar(model, example, device, args.new)}
    if not args.no_compiled_baseline:
        builders["transformers_compiled"] = lambda: _transformers_compiled(model, args.new)
    if not args.no_recompute:
        builders["truestar_recompute"] = lambda: _recompute(model, example, device, args.new)
    for arm, make in builders.items():
        try:
            fn = make()
            got = fn(ids)
            _sync(device)
            arms[arm] = fn
            notes[arm] = {"tokens_equal_transformers": bool(torch.equal(got.cpu(), want.cpu()))}
            if arm.startswith("truestar"):
                notes[arm]["bitwise_repeat"] = bool(torch.equal(fn(ids), got))
        except Exception as e:   # noqa: BLE001  (an arm that cannot run is reported, with the reason)
            notes[arm] = {"failed": f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"}
    if args.step_kernel and device == "cuda" and "truestar" in arms:
        from truestar.linattn import triton_kernels as TK
        base = arms["truestar"]

        def stepped(x):
            old, TK.STEP_MAX_T = TK.STEP_MAX_T, 1
            try:
                return base(x)
            finally:
                TK.STEP_MAX_T = old
        try:
            got = stepped(ids)
            arms["truestar_step_kernel"] = stepped
            notes["truestar_step_kernel"] = {"tokens_equal_transformers": bool(torch.equal(got.cpu(), want.cpu())),
                                             "bitwise_repeat": bool(torch.equal(stepped(ids), got))}
        except Exception as e:   # noqa: BLE001
            notes["truestar_step_kernel"] = {"failed": f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"}
    ok = notes.get("truestar", {})
    if not (ok.get("tokens_equal_transformers") and ok.get("bitwise_repeat")):
        return {"model": name, "notes": notes, "timed": False,
                "reason": "the Truestar decode is not token equal to transformers and bitwise stable; nothing timed"}
    row = {"model": name, "batch": args.batch, "prompt": args.prompt, "new": args.new, "notes": notes, "timed": False}
    if args.dry:
        return row
    times = {arm: [] for arm in arms}
    rng = random.Random(0)
    for _ in range(args.rounds):
        order = list(arms)
        rng.shuffle(order)
        for arm in order:
            times[arm].append(_time(arms[arm], ids, device, args.warm))
    row["timed"] = True
    row["arms"] = {}
    for arm, ts in times.items():
        ts = sorted(ts)
        med = statistics.median(ts)
        row["arms"][arm] = {"median_s": med, "min_s": ts[0], "max_s": ts[-1],
                            "p25_s": ts[len(ts) // 4], "p75_s": ts[(3 * len(ts)) // 4],
                            "tokens_per_s": args.batch * args.new / med}
    base = row["arms"]["transformers"]["median_s"]
    for arm, r in row["arms"].items():
        r["speedup_vs_transformers"] = base / r["median_s"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--families", default=",".join(th.LOWERED_2026))
    ap.add_argument("--wide", action="store_true", help="also a Mamba 2 and a Qwen3.5 model of a realistic width")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt", type=int, default=16)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--warm", type=float, default=0.5)
    ap.add_argument("--step-kernel", action="store_true")
    ap.add_argument("--no-compiled-baseline", action="store_true")
    ap.add_argument("--no-recompute", action="store_true")
    ap.add_argument("--dry", action="store_true", help="run every arm and check once; time nothing")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import transformers
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = [n for n in args.families.split(",") if n] + (["mamba2_wide", "qwen3_5_wide"] if args.wide else [])
    header = {"device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
              "baseline_kernels": {m: importlib.util.find_spec(m) is not None
                                   for m in ("mamba_ssm", "causal_conv1d", "fla")},
              "rounds": args.rounds, "warm_s": args.warm, "tf32": False}
    print(json.dumps(header))
    rows = []
    for name in names:
        try:
            row = _case(name, args)
        except Exception as e:   # noqa: BLE001
            row = {"model": name, "timed": False, "reason": f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"}
        rows.append(row)
        print(json.dumps(row))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"header": header, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
