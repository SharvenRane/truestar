# GPU health audit (`truestar.gpuaudit`)

Written 2026-11-30. Code: `src/truestar/gpuaudit/`; tests
`tests/test_gpuaudit.py`.

Silent data corruption on GPUs is measured in production (AEGIS, OSDI 2026, usenix.org/system/files/osdi26-lei.pdf:
18 incidents and 13 faulty GPUs in 35 million GPU hours, most escaping NaN checks; the authors' numbers). Existing replay checks need training made
deterministic first. Truestar's same bits mode (docs/CROSS_VENDOR.md) gives one answer per case on
every healthy device of any model or vendor (proven so far on one NVIDIA and one AMD GPU, docs/CROSS_VENDOR.md),
so a burn in needs no tolerance. Status: PROVISIONAL until GPUs of more models run it.

```
python -m truestar.gpuaudit run --device cuda:0 --out node7.json --repeats 3
python -m truestar.gpuaudit combine node*.json                 # peers vote
python -m truestar.gpuaudit combine node7.json --golden good.json
```

Cases: Truestar kernels from `kernel/rocm_cases` (pointwise, softmax, long row sum, max pool,
float32, TF32, float16 and bfloat16 linear, causal attention, 3x3 conv) on portable inputs.

* **repeat**: every case `repeats` times; differing bits on one device = an unstable device.
* **peers**: a device whose bits differ from the strict majority of 3 or more devices is named; any
  split without a strict majority (two devices that disagree, two against two) names every device
  (`disagree`): in same bits mode one of them is wrong, or the mode broke.
* **golden**: with a known good run, every device is checked against it alone (one device is
  enough). The CPU backend's run is a golden for the cases it runs (`CPU_CASES`).
* **float64**: error against the float64 reference under a coarse bar per dtype (a lone device
  whose wrong answer repeats, with no peers and no golden); any NaN or inf where float64 is finite
  is a finding.
* **versions**: runs record torch, Triton and Truestar versions. A golden of other inputs is not
  comparable (finding); other versions are warnings, not faults (the bits decide). Goldens are keyed
  by device class: Triton is not compared when the golden or the run is a CPU run.

Proof (tests, CPU): a run with one flipped output byte in one repeat is close to float64 and its
first repeat is clean (fail before: nothing in it looks wrong), and the audit names it (`repeat`);
a stuck corruption is named by peers and by a golden run; a wrong answer 10x over the bar is named
by the float64 check. GPU (G14, RTX 5060 Laptop, 11-30, heads 046663a3 and 601fcb21, log reports/edge_certs/g14_gpu_2026-11-30.log in the research folder): the three CPU cases give the CPU
backend's bits exactly; all 12 default cases repeat bit for bit 3 times under their bars; a flipped
repeat is named. A second GPU model has not run it yet.
