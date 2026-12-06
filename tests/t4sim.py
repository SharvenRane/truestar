"""pytest plugin: run the CUDA tests on this GPU as on a Tesla T4 (sm_75, 64 KiB of shared memory
per block). Use: ``pytest -p t4sim tests/...`` (the tests directory is on sys.path).

* Triton's device properties report max_shared_mem 65536, so its own load check (CompiledKernel
  when it loads a binary) raises the OutOfResources the T4 raises, at the same place, whoever
  launched it, and every reader of the property (compiler/attention_bwd.py stages) sees the T4's.
* kernel.triton_backend.device_limits reports 65536 bytes per program and 40 SMs, so planning
  (default tiles, wave counts, the shared memory budget, smemfit's shrinks) sees the T4's.
* With T4SIM_CAP=1, torch.cuda.get_device_capability reports (7, 5), so capability checks (fp8,
  portable tensor cores, TF32, Lumen) take their sm_75 branch. Triton still compiles for this GPU,
  so a kernel that only fails to compile on sm_75 is shown by its refusal, not by the compile.

Never imported by the product; a test tool only (a development branch, Kaggle T4 suite 2026-12-01).
"""
import os

T4_SMEM = 65536
T4_SMS = 40


def pytest_configure(config):
    import torch
    if not torch.cuda.is_available():
        return
    import triton
    utils = triton.runtime.driver.active.utils
    real = utils.get_device_properties

    def props(device):
        p = dict(real(device))
        p["max_shared_mem"] = min(int(p["max_shared_mem"]), T4_SMEM)
        return p
    utils.get_device_properties = props       # Triton's load check and every reader of the property
    from truestar.kernel import triton_backend as tb
    dev = torch.cuda.current_device()
    _, _, mem = tb.device_limits()
    tb._LIMITS[dev] = (T4_SMS, T4_SMEM, mem)
    if os.environ.get("T4SIM_CAP") == "1":
        torch.cuda.get_device_capability = lambda device=None: (7, 5)
    config._t4sim = True


def pytest_report_header(config):
    return f"t4sim: shared memory per block {T4_SMEM}, capability " + \
        ("(7, 5)" if os.environ.get("T4SIM_CAP") == "1" else "real")
