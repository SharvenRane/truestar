"""(Run it as a private Kaggle script kernel with a T4 and internet on: kaggle kernels push.)
Fresh Kaggle notebook: one command install of Truestar from PyPI, then the notebook code of
docs/GETTING_STARTED.md (In a notebook).

Records the notebook's preinstalled Python, torch and CUDA, runs exactly the documented one command
(pip install "truestar[cpu-kernels]"), records whether pip changed torch, then runs the guide's code:
a compiled training step on CPU and on the GPU, verified against float64 on the first call, plus a
bitwise rerun of the GPU step. Writes /kaggle/working/first10.json. Nothing here is a gate timing.
"""
import json
import os
import platform
import subprocess
import sys
import time

OUT = "/kaggle/working"
R = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "python": sys.version.split()[0],
     "platform": platform.platform()}


def save():
    with open(os.path.join(OUT, "first10.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)


def freeze():
    out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    return dict(l.split("==", 1) for l in out.splitlines() if "==" in l)


before = freeze()
R["torch_before"] = before.get("torch")
R["nvidia_smi"] = subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", shell=True,
                                 capture_output=True, text=True).stdout.strip()
save()

# ---- the one command
t0 = time.time()
p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "truestar[cpu-kernels]"],
                   capture_output=True, text=True)
R["install_s"] = round(time.time() - t0, 1)
R["install_rc"] = p.returncode
R["install_tail"] = p.stdout.splitlines()[-3:] + p.stderr.splitlines()[-5:]
after = freeze()
R["changed"] = {k: [before.get(k), v] for k, v in after.items() if before.get(k) != v}
R["torch_after"] = after.get("torch")
save()
print(json.dumps(R, indent=1))
if p.returncode:
    sys.exit("install failed")

# ---- the guide's code, in a fresh interpreter (as a notebook cell after the install would be)
GUIDE = r'''
import json, time, torch, truestar
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor

res = {"truestar": truestar.__version__, "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
D, H, C, B = 16, 64, 4, 32
net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))

@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)

def batches(n, device):
    for i in range(n):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(B, D, generator=g)
        yield x.to(device), x[:, :C].argmax(-1).to(device)

def run(device):
    ex = CompiledExecutor(device, "float32")
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor=ex)
    t0 = time.time()
    state, hist = truestar.fit(step, step.init(net.init(seed=0)), batches(30, device))
    ran = [cp for cp in ex.programs if cp.max_error is not None]
    return {"verified": bool(ran) and all(cp.verified for cp in ran),
            "largest_error": max(cp.max_error for cp in ran) if ran else None,
            "loss_first": hist[0].loss, "loss_last": hist[-1].loss, "seconds": round(time.time() - t0, 1),
            "state": state}

def bits(state):
    import hashlib
    h = hashlib.sha256()
    def walk(t):
        if isinstance(t, dict):
            for k in sorted(t):
                walk(t[k])
        elif isinstance(t, (list, tuple)):
            for v in t:
                walk(v)
        elif torch.is_tensor(t):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    walk(state.params)
    return h.hexdigest()[:16]

for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
    try:
        a = run(dev)
        b = run(dev)
        res[dev] = {k: a[k] for k in ("verified", "largest_error", "loss_first", "loss_last", "seconds")}
        res[dev]["bitwise_rerun"] = bits(a["state"]) == bits(b["state"])
        res[dev]["sha"] = bits(a["state"])
    except Exception as e:
        import traceback
        res[dev] = {"error": f"{type(e).__name__}: {e}"[:2000], "tb": traceback.format_exc()[-3000:]}
print("GUIDE", json.dumps(res, default=str))
'''
with open("/tmp/guide.py", "w") as f:
    f.write(GUIDE)
t0 = time.time()
g = subprocess.run([sys.executable, "/tmp/guide.py"], capture_output=True, text=True)
R["guide_s"] = round(time.time() - t0, 1)
R["guide_rc"] = g.returncode
line = [l for l in g.stdout.splitlines() if l.startswith("GUIDE ")]
R["guide"] = json.loads(line[-1][6:]) if line else None
R["guide_stderr_tail"] = g.stderr.splitlines()[-30:]
t0 = time.time()
c = subprocess.run(["truestar", "switches"], capture_output=True, text=True)
R["cli_rc"] = c.returncode
save()
print(json.dumps({k: v for k, v in R.items() if k != "guide_stderr_tail"}, indent=1, default=str))
print("\n".join(R["guide_stderr_tail"]))
