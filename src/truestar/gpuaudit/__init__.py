"""GPU health audit by replay and float64 check (docs/GPU_AUDIT.md).

    python -m truestar.gpuaudit run --device cuda:0 --out node7.json [--repeats 3]
    python -m truestar.gpuaudit combine node*.json [--golden golden.json]

Each device runs a fixed set of Truestar kernels (``kernel/rocm_cases``) in the same bits mode
(deterministic, round once math, order free sums, portable tensor cores: docs/CROSS_VENDOR.md) on
portable inputs (the same bits on every platform). Same bits mode gives one answer for a case on
every healthy device, of any GPU model or vendor, so a burn in needs no tolerance:

* **repeat**: every case runs ``repeats`` times; differing bits on one device = an unstable or
  faulty device (silent data corruption caught in the act);
* **peers**: a device whose bits differ from the strict majority of the other devices (any model)
  is named; with a ``golden`` file (a known good run) every device is checked against it alone;
* **float64**: each case's error against the float64 reference must stay under a coarse sanity
  bar for its dtype (catches a device whose answer is wrong and repeatable, when there are no peers
  and no golden file).
"""

from .audit import (BARS, DEFAULT_CASES, Finding, combine, device_options, run_device)

__all__ = ["BARS", "DEFAULT_CASES", "Finding", "combine", "device_options", "run_device"]
