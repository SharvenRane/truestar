"""sm_75 (T4) only attention tiles (owner call 12-01): planning checks that run anywhere. The T4 picks
smaller backward tiles (attention_bwd.TILES_SM75) and forward blocks of at most 64 x 32 with 4 warps
and one stage; every other GPU keeps its tables (their bits: tests/test_xvendor.py on the PC; the T4
itself: the Kaggle T4 suite)."""
import pytest
import torch

from truestar.compiler import attention_bwd as AB
from truestar.kernel import ir as kir
from truestar.kernel import triton_backend as tb
from truestar import kernel as K


@pytest.fixture
def cap(monkeypatch):
    def set_cap(c):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: c)
    return set_cap


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128])
def test_backward_tiles_change_on_sm75_only(cap, dtype, d):
    shared = AB._configs(d, dtype, "x3" if dtype == torch.float32 else "ieee")
    for c in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0)):
        cap(c)
        assert AB.configs(d, dtype, "x3" if dtype == torch.float32 else "ieee", device="cuda") == shared
    cap((7, 5))
    t4 = AB.configs(d, dtype, "x3" if dtype == torch.float32 else "ieee", device="cuda")
    assert t4 == AB.TILES_SM75[64 if d <= 64 else 128] and t4 != shared
    prec = "x3" if dtype == torch.float32 else "ieee"
    assert AB.configs(d, dtype, prec) == shared    # no device given (scripts, planning): the shared table


def _attention_plan(dtype, D):
    q, k, v = (kir.buffer(n, (K.sym("T"), D), dtype) for n in ("q", "k", "v"))
    i, j, e, d = K.axis("i", K.sym("T")), K.axis("j", K.sym("T")), K.axis("e", D), K.axis("d", D)
    s = kir.reduce_sum(e, q[i, e] * k[j, e])
    o = kir.reduce_sum(j, K.softmax_weight(s, over=j) * v[j, d])
    p = tb.plan(kir.canonicalize(kir.kernel(f"att_{dtype}_{D}", [kir.output("o", (i, d), o, "float32")]))[0])
    assert p.kind == "attention"
    return p


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("D", [64, 128])
def test_forward_blocks_change_on_sm75_only(cap, dtype, D):
    p = _attention_plan(dtype, D)
    env = {n: 2048 for n in ("s0", "s1", "s2")}      # every symbolic size of the plan (T)
    cap((12, 0))
    shared = tb._attention_blocks_shared(p, env)
    assert tb._attention_blocks(p, env) == shared
    cap((7, 5))
    t4 = tb._attention_blocks(p, env)
    assert t4["BM"] <= 64 and t4["BN"] <= 32 and t4["num_warps"] == 4 and t4["num_stages"] == 1
    with tb.target_limits(70, 101376, 16 << 30):    # planning for another target: never the T4 rule
        assert tb._attention_blocks(p, env) == tb._attention_blocks_shared(p, env)
    # a named sm_75 NVIDIA target (the torch free runtime on a T4): the T4 rule; an AMD target
    # or one without a capability: never
    with tb.target_limits(70, 101376, 16 << 30, nvidia=True, cc=(7, 5)):
        assert tb._attention_blocks(p, env) == dict(t4)
    for kw in (dict(nvidia=False, cc=(7, 5)), dict(nvidia=True, cc=(8, 0)), dict(nvidia=True)):
        with tb.target_limits(70, 101376, 16 << 30, **kw):
            assert tb._attention_blocks(p, env) == tb._attention_blocks_shared(p, env), kw


T4 = (40, 65536, 15 << 30)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("prod", ["ieee", "x3"])
def test_runtime_and_torch_path_plan_the_same_config_on_a_t4(monkeypatch, dtype, D, prod):
    """Fail before: the torch free runtime plans inside target_limits, where _sm75 was
    False, so on a T4 it planned the non T4 forward tile (f32 d64 128x32 w4 s3 against the torch path's
    64x32 w4 s1). Now it names its device's capability (triton_launch._cc) and both plan the same."""
    from truestar.runtime import triton_launch as tl
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", prod)
    p = _attention_plan(dtype, D)

    class Dev:                       # the runtime's description of a T4 (runtime.cuda.CudaDevice)
        capability, sm_count, shared_per_block_optin, shared_per_block, total_memory = (7, 5), *T4[:2], 49152, T4[2]

    for n in (70, 1024, 2048):
        env = {s: n for s in ("s0", "s1", "s2")}
        with tb.target_limits(*tl._limits(Dev), nvidia=True, cc=tl._cc(Dev)):
            runtime = tb.default_config(p, env)
        with monkeypatch.context() as m:
            m.setattr(tb, "device_limits", lambda: T4)
            m.setattr(tb, "_device_cc", lambda: (7, 5))
            m.setattr(tb, "_nvidia_target", lambda: True)
            torch_path = tb.default_config(p, env)
        assert runtime == torch_path, (n, runtime, torch_path)
        assert runtime["BM"] <= 64 and runtime["BN"] <= 32 and runtime["num_warps"] == 4 and runtime["num_stages"] == 1


def test_sm75_reads_the_planning_device_not_device_zero(monkeypatch):
    """on a box with a T4 and another GPU each plan takes the rule of its own device. The
    torch path plans under torch.cuda.device(<the inputs' device>) (kernel/compiler.py), and _device_cc
    asks for that index; attention_bwd.sm75 asks for the tensors' device."""
    caps = {0: (12, 0), 1: (7, 5)}
    asked = []

    def get_cap(device=None):
        asked.append(device)
        assert device is not None, "the capability must be asked for an explicit device"
        return caps[torch.device(device).index if not isinstance(device, int) else device]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_cap)
    for cur, want in ((0, False), (1, True), (0, False)):
        monkeypatch.setattr(torch.cuda, "current_device", lambda c=cur: c)
        assert tb._sm75() is want
    assert AB.sm75(torch.device("cuda", 1)) and not AB.sm75(torch.device("cuda", 0))


@pytest.mark.parametrize("sm_75", [False, True])
def test_backward_keeps_its_tiles_or_refuses_off_sm75(monkeypatch, sm_75):
    """Fail before: where one stage of a GPU's own table was over its shared memory,
    _fitted ran TILES_SM75 on ANY GPU (other bits, silently). Now a GPU that is not sm_75 keeps its
    table and gets TS700 with .shared (need, limit); only sm_75 plans TILES_SM75, through configs."""
    from truestar.kernel.triton_backend import ConfigResourceError

    class OutOfResources(Exception):
        name, required, limit = "shared memory", 70000, 65536

    used = []

    def fake_triton(*a, cfg=None, num_stages=None, **kw):
        used.append(cfg)
        if cfg is None and not sm_75:     # this GPU's own table: over at every stage count
            raise OutOfResources()
        return "ran"

    monkeypatch.setattr(AB, "_triton", fake_triton)
    monkeypatch.setattr(AB, "sm75", lambda device: sm_75)
    q = torch.zeros(1, 1, 128, 64)
    if sm_75:
        assert AB._fitted(q, q, q, q, q, 0.125, True, False, None, False) == "ran"
        assert AB.configs(64, torch.float32, "x3", device="cuda") == AB.TILES_SM75[64]
        return
    with pytest.raises(ConfigResourceError, match="TS700") as ei:
        AB._fitted(q, q, q, q, q, 0.125, True, False, None, False)
    assert ei.value.shared == (70000, 65536)
    assert all(c is None for c in used), used     # never the T4 table
