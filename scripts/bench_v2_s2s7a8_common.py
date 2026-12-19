"""Shared pieces of the scoring v2 scripts of groups S2, S7 and A8 (bench_v2_s2_train.py,
bench_v2_s2_infer.py, bench_v2_s2_conv.py, bench_v2_s7.py, bench_v2_a8.py), on top of
scripts/bench_v2_common.py. No torch at import: the JAX child imports this module too.

* ``gate_pass``: the gate pass of one of those scripts (no ``--framework``): the prep files first
  (bench_v2_s2s7a8_prep.ensure, in this torch process, outside every timer), then
  bench_v2_common.orchestrate with every set (ts, pt, jx) unless ``--sets`` says otherwise.
* ``child_args``: the arguments of one framework's child.
* ``run_side``: one timed side through bench_v2_common.timed (the gate case first), written with
  Out.row; a side that fails is an error row (``except Exception`` only: a gate refusal is a
  SystemExit and ends the child).
* The S2 tables (conv layers of scripts/bench_conv_bwd.py, the pt and jx model rows) and the torch
  helpers of the S2 model rows.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_v2_common as C  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402

CLS = "default"
ALL_SETS = "ts,pt,jx"
LR = 1e-3


def with_all_sets(argv):
    """The gate pass argv with ``--sets ts,pt,jx`` added when it names no sets (orchestrate's own
    default leaves the ts rows out)."""
    argv = list(argv)
    if not any(a == "--sets" or a.startswith("--sets=") for a in argv):
        argv += ["--sets", ALL_SETS]
    return argv


def prep_before_children(groups):
    """The gate pass writes the prep files its children read (JAX has no torch to write them)."""
    if groups and os.environ.get("V2_NO_PREP") != "1":
        P.ensure(groups)


def child_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=["torch", "jax", "truestar"], required=True)
    ap.add_argument("--sets", default=ALL_SETS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="", help="substrings separated by commas; a row runs when any is in its label")
    ap.add_argument("--cell", nargs="*", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.set_list = [s for s in a.sets.split(",") if s]
    return a


def want(rows, label):
    """``--rows`` selection: empty runs every row, else any comma separated substring of the label."""
    return not rows or any(s and s in label for s in rows.split(","))


def run_side(out, set_, row, side, build, sync, cls=CLS, timer=None, **extra):
    """build() -> call, or (call, check dict). Times call with bench_v2_common.timed (gate case first);
    any Exception in build or timing becomes the side's error row."""
    try:
        got = build()
        call, check = got if isinstance(got, tuple) else (got, None)
        ms, rounds, inner = (timer or C.timed)(call, sync)
    except Exception as e:  # noqa: BLE001 (a failed side is a LOSS row; a gate refusal is a SystemExit)
        print(traceback.format_exc()[-3000:], file=sys.stderr, flush=True)
        return out.row(set_, row, cls, side, error=f"{type(e).__name__}: {e}", **extra)
    if check is not None:
        extra = {**extra, "check": check}
    return out.row(set_, row, cls, side, ms=ms, rounds=rounds, inner=inner, **extra)


def noted_side(out, set_, row, side, notes, cls=CLS, **extra):
    """A side that cannot exist for this row (not attempted): a row with ``notes``, never ``error``."""
    return out.row(set_, row, cls, side, notes=notes, **extra)


def no_sync(_out=None):
    return None


# ============================================================================= S2 tables

# (name, Cin, Cout, k, stride, pad, H in, count in resnet18): scripts/bench_conv_bwd.py LAYERS (a test
# keeps the two equal; that script imports torch and Truestar, so the JAX child cannot import it)
LAYERS = [
    ("stem7x7s2", 3, 64, 7, 2, 3, 224, 1),
    ("l1_3x3", 64, 64, 3, 1, 1, 56, 4),
    ("l2_3x3s2", 64, 128, 3, 2, 1, 56, 1),
    ("l2_1x1s2", 64, 128, 1, 2, 0, 56, 1),
    ("l2_3x3", 128, 128, 3, 1, 1, 28, 3),
    ("l3_3x3s2", 128, 256, 3, 2, 1, 28, 1),
    ("l3_1x1s2", 128, 256, 1, 2, 0, 28, 1),
    ("l3_3x3", 256, 256, 3, 1, 1, 14, 3),
    ("l4_3x3s2", 256, 512, 3, 2, 1, 14, 1),
    ("l4_1x1s2", 256, 512, 1, 2, 0, 14, 1),
    ("l4_3x3", 512, 512, 3, 1, 1, 7, 3),
]
CONV_BATCH = 16
CONV_MODES = ("fp32", "tf32", "bf16")


def conv_rows():
    """(label, mode, kind, layer) of every conv row: wgrad on every layer, dgrad on every layer but
    the stem (its input has no gradient), modes fp32, tf32, bf16: 63 rows."""
    out = []
    for mode in CONV_MODES:
        for kind in ("wgrad", "dgrad"):
            for layer in LAYERS:
                if kind == "dgrad" and layer[0].startswith("stem"):
                    continue
                out.append((f"conv {mode} {kind} {layer[0]}", mode, kind, layer))
    return out


TRAIN_TS = "S2_train resnet18 B16 SGD fp32"
GAP_ROWS = (("mlp", "infer_fp32"), ("resnet18", "infer_bf16"))     # S2_gapinfer <workload> <cfg>

MODEL_ROWS = [  # (set, label, data, arch, kind, batch)
    ("pt", "S2_pt resnet50 train bf16 B32 224", "s2_resnet50_b32", "resnet50", "train", 32),
    ("pt", "S2_pt convnext_tiny infer bf16 B32 224", "s2_convnext_b32", "convnext_tiny", "infer", 32),
    ("pt", "S2_pt mobilenet_v3_large infer bf16 B64 224", "s2_mobilenet_b64", "mobilenet_v3_large", "infer", 64),
    ("jx", "S2_jx resnet50 train bf16 B64 224", "s2_resnet50_b64", "resnet50", "train", 64),
    ("jx", "S2_jx convnext_tiny infer bf16 B64 224", "s2_convnext_b64", "convnext_tiny", "infer", 64),
]


def model_rows(kind, sets, rows):
    return [r for r in MODEL_ROWS if r[4] == kind and r[0] in sets and want(rows, r[1])]


def tv_model(arch, d):
    """The torchvision module of a prep file (its w__ state dict), eval form."""
    import numpy as np
    import torch
    import torchvision
    m = getattr(torchvision.models, arch)(weights=None)
    m.load_state_dict({k[3:]: torch.from_numpy(np.array(d[k])) for k in d.files if k.startswith("w__")})
    return m.eval()


def rel_t(o, ref):
    import numpy as np
    o = o.detach().double().cpu().numpy()
    return float(np.abs(o - ref).max() / max(np.abs(ref).max(), 1e-300))


def pin_flags():
    """IEEE float32 (TF32 off) and cuDNN benchmark on, the flags of every S2 model row."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True


def free_cuda():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def fresh_compile():
    """A clean torch.compile state before a compiled side is built (scripts/bench_compile_state.py)."""
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()
