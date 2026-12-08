# Speculative decoding that never changes the output

`truestar.specdec` runs greedy speculative decoding: a small draft model proposes `k` tokens, the
target scores them in one call over `k + 1` query rows, and the round keeps the longest prefix the
target agrees with plus the target's own next token. In exact arithmetic that is the target's greedy
output. In floating point it is only when the target's logits for a row do not depend on how many
query rows the call has; on ordinary stacks they do, and the "lossless" output drifts (batched
implementations: arXiv 2510.22876; precision: arXiv 2609.15504; batch invariance as the prerequisite:
arXiv 2607.17283; verified speculation for determinism: LLM-42, arXiv 2601.17768).

```python
from truestar import specdec as SD
SD.check_rows(target, prompt, kc, vc, rows=k + 1)   # TS706 row invariant, TS705 not
toks, stats = SD.speculative(target, draft, prompt, steps, k, tk, tv, dk, dv)
assert torch.equal(toks, SD.greedy(target, prompt, steps, tk2, tv2))
```

`check_rows` feeds the same tokens as one call and one at a time from the same cache and compares
logits and caches bitwise. A Truestar program compiled in deterministic mode passes (no split K; each
row's reduction over keys runs the same way for one row and many, docs/PREFIX_CHECK.md). Eager
PyTorch does not, even in float64: about 1e-15 on CPU (`tests/test_specdec.py`).

| code | severity | meaning |
|---|---|---|
| TS706 | info | `spec_rows_invariant`: one row and the verify width give the same bits |
| TS705 | error | `spec_rows_variant`: they differ (first row and largest difference named); speculative decoding would change the tokens |

## Measured (RTX 5060 Laptop GPU, batch 1, deterministic float32)

A byte level target (8 layers, dim 384) and draft (2 layers, dim 128), trained in session on the
Python standard library's source (`scripts/specdec_pair.py`, about 4 minutes, rebuilt from its seed
anywhere), 8 held out prompts of 64 bytes, 128 new tokens (`scripts/bench_specdec.py`). Tokens were
bitwise equal to greedy decoding on every prompt at every `k`; row invariance TS706 at 3 to 7 rows.

| method | ordinary compiled calls (main) | CUDA graph replay (with laptop-fp16decode) | acceptance | tokens per target call |
|---|---|---|---|---|
| greedy (baseline) | 122 tokens/s | 702 tokens/s | | 1.00 |
| speculative k=2 | 151 (1.24x) | 926 (1.32x) | 0.74 | 2.46 |
| speculative k=3 | 160 (1.31x) | 987 (1.41x) | 0.66 | 2.96 |
| speculative k=4 | 159 (1.31x) | 973 (1.39x) | 0.60 | 3.36 |
| speculative k=6 | 152 (1.25x) | 1007 (1.43x) | 0.52 | 4.05 |

Main refuses a CUDA graph of the dense step (TS801, fixed on laptop-fp16decode); the graphed column
ran on main with that branch merged locally. The gain depends on the pair: a draft that agrees less
often gains less, and one that never agrees is slower than greedy (every round still pays `k` draft
calls). The tokens do not depend on the pair.

## Speculate then certify: one model, a fast compile guesses, the exact compile decides

`SD.certified_greedy(fast, exact, prompt, steps, window, kc, vc)` needs no draft model. `exact` is
the step whose bits are the contract (compiled `same_bits=True`, or deterministic), `fast` is a
cheaper compile of the same model (TF32, no determinism, vendor kernels). Both run on one shared
dense cache. Per window the fast path guesses `window - 1` tokens one row at a time, then the exact
path runs once over the `window` rows, writing exact K and V over every row the fast path wrote, and
its argmax per row is the exact greedy token after that row. The guesses it agrees with, in order,
are kept with its own next token; every row after the last kept one, and every row past the
requested tokens, is restored from a copy taken before the window.

```python
toks, kc, vc, stats, logits = SD.certified_greedy(fast, exact, prompt, steps, 8, kc, vc,
                                                  logits=True, check=True)
```

What is certified: the tokens, the exact logits of every emitted token and the KV cache, bitwise
those of one row exact greedy decoding (rows `[0, T0 + steps - 1)` as that decode leaves them, every
other row as passed in), provided the exact step is row invariant (`check=True` runs `check_rows` at
the window and refuses TS705). The fast path never reaches an output; a fast path that is always
wrong costs speed only. Every exact call after the prefill has `window` rows and every fast call one,
so CUDA graph replay needs one graph per path. A step that updates the cache in place must write only
its own rows (a compiled dense step's `index_copy` does).

Measured (RTX 5070 Ti, 2026-12-07, HuggingFaceTB/SmolLM2-360M, 32 layers, float32, batch 1, both
paths replayed from CUDA graphs, 6 prompts of 12 tokens, 128 new tokens, best of 3 interleaved
rounds; rotary cos and sin read from a float64 rounded table because the same_bits mode has no round
once cos, TS1092; dev measurement, result file not published yet, so the table is provisional):

| method | tokens/s | vs exact greedy | agreement | exact calls per token | bitwise equal to exact greedy |
|---|---|---|---|---|---|
| exact greedy (same_bits, one row per call) | 60 | 1.00x | | 1.00 | reference |
| fast only (TF32, not certified) | 258 | 4.29x | | 0 | tokens equal on 6 of 6 prompts |
| certified, window 2 | 95 | 1.58x | 0.997 | 0.51 | tokens, logits and KV, 6 of 6 |
| certified, window 4 | 139 | 2.31x | 1.000 | 0.26 | tokens, logits and KV, 6 of 6 |
| certified, window 8 | 180 | 3.00x | 1.000 | 0.13 | tokens, logits and KV, 6 of 6 |

L40S and A10G rows are owed. The gain depends on agreement: here the TF32 compile
agreed with same_bits on almost every token; a fast path that disagrees often (FP8, another vendor)
gains less, and the window should shrink. Batch 1 and greedy only, like `speculative`.

## Limits

* Greedy only. Speculative sampling keeps the target's distribution, not its samples: the accept test
  draws extra random numbers. A keyed sampler (one random number per position from a key) would make
  it equal to plain keyed sampling; not built.
* Batch 1: each sequence accepts its own number of tokens.
* No multi token prediction head drafting yet (no model here has one); a separate draft model only.
* The round loop reads the accepted count on the host once per round.
