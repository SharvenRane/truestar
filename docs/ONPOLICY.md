# Bitwise on policy RL (`truestar.onpolicy`)

First written 2026-11-30.

In RL post training the sampler computes each token's logprob in a prefill and then one token at a
time against a KV cache, in padded batches; the trainer recomputes it in one teacher forced forward.
When the two disagree the importance ratio is not exactly 1 and training drifts. `truestar.onpolicy`
runs both roles on one model definition, the native `truestar.models.DecoderLM`, compiled by
Truestar's executor, and checks that the numbers are bitwise equal.

```python
from truestar import onpolicy as OP

pm = OP.PolicyModel(model, device="cuda")              # trainer and sampler programs of one model
clock = OP.PolicyClock(params, max_lag=0)
rolls = pm.generate(params, prompts, 32, temperature=1.0, top_k=50, top_p=0.95, seed=1, chunk=16,
                    version=clock.current)
lps = pm.score(params, rolls, clock=clock)              # bitwise equal to [r.logprobs for r in rolls]

sender = OP.DeltaSender(sampler_params)                 # after an optimizer step:
d = sender.encode(new_params, clock.advance(new_params))
OP.apply_delta(sampler_params, d)                       # only the changed words, hash checked
```

## What each sample carries

| field | what |
|---|---|
| `tokens`, `logprobs` | generated ids and each one's float64 logprob under its own mask and temperature |
| `masks` | the kept vocabulary after top k, top p (packed bits per token) |
| `routes` | experts every routed layer chose at every position, `[routed layers, positions, k]` |
| `version` | `PolicyVersion(step, digest)`: optimizer steps and a blake2b digest of the weights |

`score` replays the routes (`DecoderLM(..., routes=)` forces each routed layer's experts; the
weights are still the router's probabilities of them) and scores over the sampler's mask. The
logprob definition is `serve.engine.logprobs_rows` (round once exp and log, a balanced sum over
the vocabulary: bits that depend only on the row) over `x / temperature` with masked entries at
-inf, which add an exact zero.

## Codes

* TS1830: a sample lags the trainer's policy by more than `max_lag` steps, or carries no version.
* TS1831: a sample's digest is not the trainer's digest at the step it names (the sampler ran other
  weights).
* TS1832: after a delta sync the sampler's weights do not hash to the trainer's.

## Tensor parallel (`onpolicy.tp`)

A model built with `row_segments=4` computes o_proj and the dense down_proj as
`models.TreeLinear`: four fixed contiguous segments of the input features, each contracted on its
own, added `(s0 + s1) + (s2 + s3)`. At TP n (1, 2, 4) rank r holds the contiguous heads and MLP
features of segments `r 4/n .. (r+1) 4/n - 1`, computes their subtree, and the ranks all gather the
roots and finish the same tree fused with the residual add (`tree_residual`, one Triton kernel on
CUDA). The trainer and the sampler run the segmented model too, so TP 2 and TP 4 trainer logits are
bitwise the TP 1 trainer's and the sampler's. `tp_train_logits(..., ranks="process")` runs one
process per rank with a gloo all gather.

## The policy invariant mode

`PolicyModel` compiles on `CompiledExecutor(device, dtype, policy_invariant=True)`, the one switch
(the default executor is unchanged):

* contractions take the deterministic path (never the timed cuBLAS float32 call, whose bits follow
  the batch);
* every attention launch, training forward, prefill and decode alike, takes one config per dtype
  class (`triton_backend.POLICY_ATTENTION`) and never splits the keys into chunks;
* key blocks lie on a grid that starts at the sequence's first real key, never at a multiple of
  the block size or at a sliding window start: every attention call carries one leading anchor
  query row whose mask is the row's real keys (`DecoderLM(pad_attend_valid=True)`, which also lets
  padding queries attend the row's real keys; their outputs are never read), the kernel reads the
  first real key from it and starts each program at the grid point at or before the program's own
  first attendable key. A row left padded by P keys, in any query tile, with or without a sliding
  window, walks the same logical keys in the same blocks as the row unpadded; keys a row may not
  attend add exact zeros. (Anchoring at a program's first attendable key instead depended on the
  query tile under a sliding window: 262 of 393 tokens differed.)
* each key block's weights are added by the order free fixed point sum (`_ts_psum`, as in round
  once mode) and enter the running sums by spelled fused multiply adds from a zero accumulator.
  A `tl.sum` adds in the tree of the layout Triton picks, and that followed the kernel's other
  loads: the trainer's and the step's kernels index the mask as [T + 1, S] and [B, 1, T + 1, S],
  and on an RTX 5070 Ti compiled variants of the step's kernel (other argument divisibility) gave the
  weights sizePerThread [1, 1] where the trainer's had [1, 8], so with equal q, k, v and mask one
  attention output element differed (window 5, bf16, seed 23: 1 of 472 sampler tokens).
* every row reduction sum outside attention (norms, a softmax written out) is order free too
  (`order_free`, docs/ORDER_FREE_SUM.md): a `tl.sum` tree follows the block width, so a row of T
  keys in the trainer and of S keys in a decode step were added in other trees. Imported Qwen3.5 and
  Qwen3 Next run their attention as matmul, softmax and matmul kernels, and after a prompt of 7 their
  steps from KV length 16 differed (attention only Qwen3.5: 9 of 16 tokens bitwise; now 16 of 16).

## Results (2026-11-30, tests/test_onpolicy.py)

Rows of 20 to 70 tokens, every token of every row compared with the row's own batch 1 trainer
logits: trainer at batch 1, 2, 3 and 8, sampler at batch 1, 3 and 8 and prefilled in pieces of 3
and 7 (1584 tokens per model and dtype).

| arm | CPU (numba) f32, bf16 | CUDA f32 (RTX 5070 Ti) | CUDA bf16 |
|---|---|---|---|
| the same source in eager PyTorch | | 1542 of 1584 differ | 67 of 1584 differ |
| default executor, rows of 300 to 420 tokens | | 628 of 972 differ | 574 of 972 differ |
| policy invariant mode without the anchor | | 556 of 1584 differ | 549 of 972 (long rows) |
| policy invariant mode | 0 | 0 (Qwen3, Llama, Qwen3 MoE; long rows 0 of 972) | 0 (same) |

Without the sampler's mask the trainer's logprob differs on every token (32 of 32); with it, bitwise.
TP 1, TP 2 and TP 4 trainer logits are bitwise equal in float32 and bfloat16 (CUDA and CPU, ranks
inline; CPU ranks as gloo processes); in float32 they also equal the whole trainer program and the
sampler. A plain model against ranks adding their contracted halves differs on 100 of 100 tokens.
Delta sync over real AdamW steps (bfloat16 policy, tiny model): 13% of the bytes of a full sync.

## Limits

* TP covers dense pre norm blocks with full attention and the trainer forward; the sampler runs at
  TP 1 on the same segmented model. MoE layers are not split across ranks.
* Each TP rank contracts its segments in separate program calls and the ranks add the segment
  values in one host tree, so TP 1, 2 and 4 are equal in every dtype. In bfloat16 the whole trainer
  program fuses its segment contractions and adds with other rounding (on CPU: float32 segments and
  adds, one rounding; on CUDA no separate formula reproduces it), so TP n equals the TP 1 rank path,
  not the whole program. Real multi GPU collectives (NCCL) were not run.
* The anchor pass reads the score's masks once more per attention program; its cost and the mode's
  end to end overhead are not measured yet (bench freeze, 11-30).
* Gradients are not claimed bitwise; the update runs through any trainer.
