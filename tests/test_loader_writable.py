"""Weights read from safetensors can be written in place (found by wave 07 RLPOOL, 2026-12-16).

``truestar.interop.safetensors_np`` mapped each file read only, and ``RawTensor.torch()`` shared that
map with torch, which does not honour NumPy's read only flag. A leaf that ``from_pretrained`` kept
without a cast (``LoadInfo.zero_copy``) was then a view of read only pages, and the first in place
write into it (a weight sync, an optimizer step on CPU, ``param.add_``) ended the process with SIGSEGV.
The map is now private copy on write, like ``interop.load_file``: reads still share the page cache,
a write lands in the process's own pages, and the file on disk never changes.

Each write runs in a child process, so the failure before the fix is a dead child (rc -11), not a
dead test worker.
"""

import hashlib
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V, D, I, H, KV, HD = 64, 16, 32, 2, 1, 8


def _folder(tmp_path, tied=True):
    from truestar.interop.safetensors import save_file
    cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I, "num_hidden_layers": 1,
           "num_attention_heads": H, "num_key_value_heads": KV, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "hidden_act": "silu", "tie_word_embeddings": tied, "max_position_embeddings": 64,
           "torch_dtype": "bfloat16"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(3)

    def rnd(*s):
        return (torch.randn(*s, generator=g) * 0.2).to(torch.bfloat16)
    a, m = "model.layers.0.self_attn.", "model.layers.0.mlp."
    w = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D),
         "model.layers.0.input_layernorm.weight": 1 + rnd(D),
         "model.layers.0.post_attention_layernorm.weight": 1 + rnd(D),
         a + "q_proj.weight": rnd(H * HD, D), a + "k_proj.weight": rnd(KV * HD, D),
         a + "v_proj.weight": rnd(KV * HD, D), a + "o_proj.weight": rnd(D, H * HD),
         m + "gate_proj.weight": rnd(I, D), m + "up_proj.weight": rnd(I, D), m + "down_proj.weight": rnd(D, I)}
    if not tied:
        w["lm_head.weight"] = rnd(V, D)
    save_file(w, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _child(code, *args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code), *args], capture_output=True, text=True,
                          env=env, timeout=300)


_WRITE_EVERY_LEAF = """
    import sys
    import torch
    from truestar.models.loader import from_pretrained

    def leaves(t, out):
        if isinstance(t, dict):
            for v in t.values():
                leaves(v, out)
        elif isinstance(t, torch.Tensor):
            out.append(t)
        return out

    lm = from_pretrained(sys.argv[1], dtype=sys.argv[2])
    before = [x.clone() for x in leaves(lm.params, [])]
    for x in leaves(lm.params, []):
        x.add_(1)                                   # in place, as a weight sync or a CPU optimizer step does
    after = leaves(lm.params, [])
    moved = sum(int(not torch.equal(b, a)) for b, a in zip(before, after))
    again = from_pretrained(sys.argv[1], dtype=sys.argv[2])     # a second load reads the file, not our writes
    same = all(torch.equal(b, c) for b, c in zip(before, leaves(again.params, [])))
    print("ZERO_COPY", lm.info.zero_copy, "TENSORS", lm.info.tensors, "MOVED", moved, "OF", len(after), "FRESH", same)
"""


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_from_pretrained_leaves_take_in_place_writes(tmp_path, tied):
    folder = _folder(tmp_path, tied)
    st = os.path.join(folder, "model.safetensors")
    digest = _sha(st)
    r = _child(_WRITE_EVERY_LEAF, folder, "bf16")
    assert r.returncode == 0, f"rc {r.returncode} (-11 is SIGSEGV: a write into a read only map)\n{r.stderr[-3000:]}"
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("ZERO_COPY")][-1].split()
    zero_copy, tensors, moved, total, fresh = int(line[1]), int(line[3]), int(line[5]), int(line[7]), line[9]
    print("ROW loader writable", "tied" if tied else "untied", " ".join(line))
    assert zero_copy == tensors > 0                 # the leaves are still views of the map: no copy at load
    assert moved == total                           # every leaf took the write
    assert fresh == "True"                          # a new load is the file's weights
    assert _sha(st) == digest                       # the file on disk never changed


_WRITE_RAW = """
    import sys
    from truestar.interop import safetensors_np as stnp
    ck = stnp.open_checkpoint(sys.argv[1])
    t = ck["model.norm.weight"].torch()
    t.mul_(2)
    a = ck["model.layers.0.mlp.down_proj.weight"].numpy()      # numpy views of the map are writable too
    a[...] = 0
    print("OK", float(t.float().sum()))
"""


def test_raw_tensor_views_take_in_place_writes(tmp_path):
    folder = _folder(tmp_path)
    st = os.path.join(folder, "model.safetensors")
    digest = _sha(st)
    r = _child(_WRITE_RAW, folder)
    assert r.returncode == 0, f"rc {r.returncode}\n{r.stderr[-3000:]}"
    assert "OK" in r.stdout
    assert _sha(st) == digest


_TWO_OPENS = """
    import sys
    import torch
    from truestar.interop import safetensors_np as stnp
    one, two = stnp.open_checkpoint(sys.argv[1]), stnp.open_checkpoint(sys.argv[1])
    a, b = one["model.norm.weight"].torch(), two["model.norm.weight"].torch()
    keep = b.clone()
    a.add_(1)
    print("PRIVATE", torch.equal(b, keep) and not torch.equal(a, keep))
"""


def test_a_write_stays_in_the_open_that_made_it(tmp_path):
    r = _child(_TWO_OPENS, _folder(tmp_path))
    assert r.returncode == 0, f"rc {r.returncode}\n{r.stderr[-3000:]}"
    assert "PRIVATE True" in r.stdout              # each open is its own private map


_WRITE_GGUF = """
    import os
    import struct
    import sys
    import tempfile

    import numpy as np
    import torch
    from truestar.interop.gguf import read_gguf

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    head += s("general.architecture") + struct.pack("<I", 8) + s("llama")
    head += s("w") + struct.pack("<I", 2) + struct.pack("<QQ", 3, 2) + struct.pack("<IQ", 0, 0)
    head += b"\\0" * (-len(head) % 32)
    path = os.path.join(sys.argv[1], "tiny.gguf")
    with open(path, "wb") as f:
        f.write(head + w.tobytes())
    g = read_gguf(path)
    t = torch.from_numpy(g.array(g.tensors[0]))     # what the GGUF importer keeps: a view of the map
    t.add_(1)
    again = read_gguf(path).array(read_gguf(path).tensors[0])
    print("GGUF", float(t.sum()), bool((again == w).all()))
"""


def test_gguf_views_take_in_place_writes(tmp_path):
    r = _child(_WRITE_GGUF, str(tmp_path))
    assert r.returncode == 0, f"rc {r.returncode}\n{r.stderr[-3000:]}"
    assert "GGUF 21.0 True" in r.stdout            # 0..5 plus 1 each; the file still holds 0..5
