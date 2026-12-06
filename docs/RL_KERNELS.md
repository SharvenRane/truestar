# RL trainer and sampler on one kernel set: removed in 0.3, use the native path

First written 2026-11-24, rewritten 2026-12-01.

`truestar.rlkernels.rl_mode()` (0.2) was a `TorchFunctionMode` that routed a plain PyTorch model's
contractions, attention, norms, softmaxes and sums to batch and position invariant Triton kernels,
so the training forward, the prefill and token by token decoding gave bitwise equal logprobs. It
ran Truestar inside PyTorch, which Truestar does not do (Truestar is a destination, never a backend
or plugin inside another framework), so 0.3 removes it together with `KernelTrace`, `RLModeError`,
its kernels, its one device TP simulation, `truestar rlpair --kernels rl` and
`scripts/bench_rlkernels.py`. Asking for any of them raises an error that names the native path.

## The native path

```python
from truestar import onpolicy as OP

pm = OP.PolicyModel(model)        # a truestar.models.DecoderLM; CompiledExecutor(policy_invariant=True)
rolls = pm.generate(params, prompts, 32, temperature=1.0, top_p=0.95, seed=1)
assert OP.rollouts_equal([r.logprobs for r in rolls], pm.score(params, rolls))
```

The model is Truestar's own (`truestar.models`, loaded from a Hugging Face folder or built from a
config), the programs are compiled by Truestar's executor, and the policy invariant mode keeps a
row's bits independent of its batch, padding, query count and cache capacity: deterministic
contractions, one attention launch config per dtype, no split KV, and key blocks anchored at each
program's first attendable key. Tensor parallel runs real ranks (`onpolicy.tp`, gloo processes on
CPU). Measured rows, routes, sampling masks, version tags and delta weight sync: docs/ONPOLICY.md.

## What stays

* `truestar rlpair` (docs/RL_PAIR.md): the outside check that reads a trainer and a sampler run and
  names the first module and op where they diverge. It never runs inside either side.
* `truestar.rlkernels.llama`: the small Llama style decoder in plain PyTorch, a reference model for
  tests and studies (tests/test_quant.py, scripts/precision_study.py, scripts/quant_study.py,
  examples/rl_kernels_pair.py).

## What 0.2 measured (history)

On an RTX 5070 Ti the in torch kernel set gave bitwise equal per token logprobs in float32 and
bfloat16 across six paths (training forward, dynamic and static prefill, decode, chunked prefill)
where PyTorch's own kernels differed in 78 of 84 comparisons (float32), at 1.04x to 5.5x the cost of
cuBLAS per contraction. Those numbers are in docs/QUALITY_BAR.md (P15); the native path's rows are
in docs/ONPOLICY.md.
