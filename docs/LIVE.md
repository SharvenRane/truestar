# Live checks: exact redundancy at run time

Written 2026-12-06. Code: `src/truestar/live/`. Tests: `tests/test_live.py` (CPU),
`tests/test_live_gpu.py` (GPU, owed: [OWED_GPU.md](../OWED_GPU.md)). Plan 0.4 item 11.

Opt in. Nothing here runs unless you create a `LiveGuard` or a `Lockstep`; no default path, kernel or
switch changes.

## Why a second run is an exact check here

A Truestar program has one set of output bits: the same on every run and at every thread count, and
in its same bits modes the same on the GPUs measured so far ([CROSS_VENDOR.md](CROSS_VENDOR.md),
[ONPOLICY.md](ONPOLICY.md) list them).
So when a call is run a second time and any bit differs, the difference is a fault: a flipped bit in
memory or a register, a defective unit, a race, a wrong kernel. It is never rounding noise, so no
threshold has to be chosen. Fault tolerant systems built on dissimilar processors had to fall back
to threshold voting, and the threshold had no analytical rule; lanes that give one set of bits per
program do not need one.

Silent data corruption on GPUs is real but rare in production, and some defective units fire on a
tiny fraction of replays. That rarity is why the cost of a check has to be set by the user, not fixed.

## One process: `LiveGuard`

```python
import torch
from truestar.live import LiveGuard, LivePolicy

def step(x):
    return {"y": torch.tanh(x) * 3, "s": (x * x).sum()}

checked = LiveGuard(step, policy=LivePolicy(rate=0.1, seed=7))   # re-run 10% of the calls
for i in range(20):
    out = checked(torch.full((4,), float(i)))
print(checked.report()["checked"], checked.report()["mismatches"])
```

On a picked call the guard runs the primary, then the twin on the same inputs, and compares every
leaf of the two outputs bit for bit (`truestar.live.compare`). The twin is `fn` itself by default (a
second run on the same lane: it sees transient faults and nondeterminism), or any callable that must
give the same bits by construction: the same program on another thread count, executor, device or
stream. A twin that only agrees within a tolerance is not a live check; that would be a named
tolerance lane, which is an owner decision (below).

`LivePolicy` fields:

| field | default | meaning |
|---|---|---|
| `rate` | 1.0 | fraction of calls after `first` that are re-run; the pick of call i is `sha256(seed, i) < rate`, so a seed picks the same calls in every run |
| `first` | 1 | the first calls are always re-run |
| `every` | 0 | when above 0, re-run call i when `i % every == 0` instead of `rate` |
| `seed` | 0 | key of the pick |
| `budget` | None | the largest `stats.cost`; a picked call is skipped (and counted in `skipped_budget`) while the cost so far is above it. Picks then depend on timing: a cost cap traded for a reproducible pick |
| `on_mismatch` | "refuse" | "refuse": raise TS2300, the result is not returned. "alarm": warn TS2304, call `on_alarm(call, difference)`, return the primary result |
| `strikes` | 3 | after this many differences the lane is fenced: every call raises TS2301 until `reset()` (0 never fences) |
| `timing` | "inline" | "behind": the twin runs on a background thread and the result is returned at once; a difference is reported at the next call (refused under "refuse") or at `drain()`. The detection latency is one call or more |
| `clone_inputs` | False | give the twin a copy of the inputs taken before the call; without it the inputs are digested before and after the primary call (tensors on their own device) and a change is TS2302 (a function that writes its inputs would otherwise give its twin other inputs and a false alarm). `timing="behind"` always copies |

`guard.stats` counts calls, checked calls, skipped calls, differences, primary seconds, checked
primary seconds, check seconds (`twin_s`: input digests or copies, the twin, the comparison), the
`cost` (below; 1.0 means the checks doubled the time) and every `Detection` (the call,
the call it was reported at, the latency in seconds, and the first differing leaf, element and bits).
`guard.report()` is the same as a JSON ready dict.

The guard reads the outputs and never writes them. `test_observer_the_guard_never_changes_bits`
runs a compiled program with and without a guard and compares every output bit for bit.

### Cost

A checked call costs one more execution, one read of both outputs and, unless `clone_inputs` is
set, a digest of every input before and after the call. `stats.cost` is the check seconds of one
checked call over its primary seconds, times the share of calls checked. Both are timed the same
way: a checked call starts on a device with no earlier work queued and ends when its outputs are
finished. A call that is not checked is never synchronized, so its own measured time is only its
host part, and the cost does not use it. (Until 2026-12-07 the cost divided by every call's
measured time, so the denominator shrank with the rate and a low rate read too high.) The first call of a cold program includes its compile
in the primary time; warm the program before judging the cost. With `rate` r the cost is about r
times the cost of one check, set to what the user can afford. A seeded rate keeps the picks
reproducible; `budget` caps the cost instead. On a GPU the comparison runs on the device
(`torch.equal` on integer views), with no host copy.

Measured 2026-12-07 on an RTX 5070 Ti (graphics clock locked at 2392 MHz), tests/test_live_gpu.py
`test_cost_and_latency_measurement`, 10 runs, median (min to max): a CUDA MLP of 4096x256 inputs
(256 to 1024 to 256, GELU, softmax), 200 calls per rate, the program warmed first.

| rate | checked calls | `stats.cost` | wall ms per call |
|---|---|---|---|
| unguarded | 0 | | 0.246 (0.245 to 0.253) |
| 1 | 200 | 9.18 (9.14 to 10.02) | 2.93 (2.89 to 3.29) |
| 0.1 | 21 | 0.96 (0.94 to 0.97) | 0.519 (0.511 to 0.531) |
| 0.01 | 1 | 0.045 (0.044 to 0.051) | 0.248 (0.247 to 0.256) |

One check takes 2.62 ms against 0.29 ms for the checked call. Most of it is the two input digests
(about 3.1 million 16 bit halfwords each; one digest alone measured 1.6 ms), not the twin. A copy
of the same inputs measured 0.03 to 0.06 ms, so on a program like this one `clone_inputs=True` is
the cheaper setting. These are dev numbers from one machine, not a quotable row.

On the ranking GPU, the L40S (2026-12-16, 1500 MHz lock, one run each):

* the same test (dev): unguarded 0.634 ms per call; rate 1: 200 checked, cost 4.08, 3.66 ms per call;
  rate 0.1: 21 checked, cost 0.42, 0.943 ms; rate 0.01: 1 checked, cost 0.021, 0.632 ms. One check
  took 2.92 ms against 0.72 ms for the checked call. Detection latency: inline, the flipped call 3 was
  seen at call 3 (4.6 ms); behind, at call 7 (7.4 ms).
  [data/owed07/live_l40s_test.json](data/owed07/live_l40s_test.json)
* the gate script `scripts/bench_check_cost.py` through `bench_run.py` (benchspec QUOTABLE, one run; batch 4096, 5 rounds of 20,
  outputs bit equal to the unchecked program in every mode): unchecked 0.661 ms; rate 1 3.744 ms
  (overhead 4.66x); rate 0.1 0.672 ms (+1.6%); rate 0.01 0.670 ms (+1.4%).
  [data/owed07/check_cost_l40s.json](data/owed07/check_cost_l40s.json)
* the planned lockstep of a 94M Llama training step, two lanes on the one L40S (dev, `scripts/live_lockstep.py
  --spawn 2 --same-bits --steps 20 --flip-step 10 --flip-rank 1`): steps 0 to 9 agree, the bit flipped
  into `blocks.0.attn_norm.weight` on lane 1 at step 10 is refused at step 10 on both lanes (latency 0
  steps), naming that leaf; `stats.cost` 2.14 and 2.63 per lane.
  [data/owed07/live_lockstep_94m_l40s.json](data/owed07/live_lockstep_94m_l40s.json) Two GPUs of
  different vendors are still owed.

### Fault drills

`with_bit_flip(fn, calls, leaf, index, bit)` wraps a callable so that one bit of one output comes
back flipped on the chosen calls. Use it as the twin to check that a deployment's guard refuses or
alarms where it should: `test_every_call_policy_refuses_exactly_the_faulty_call` and
`test_twin_on_another_thread_count_agrees_and_catches_a_flip` (a compiled CPU program on 4 threads,
its twin on 1 thread, no difference on clean calls, the flipped call refused naming the element).
`test_training_step_under_a_live_check` checks a compiled training step every call: no false alarm,
and a flipped bit in one parameter of the twin's new state is refused at that step.

## Several processes: `Lockstep`

Each process (a lane, one device each, possibly of different vendors) runs the same program on the
same inputs and calls `Lockstep(...).check(step, outputs)` at each check point:

```
ls = truestar.live.Lockstep(on_mismatch="vote")    # after torch.distributed.init_process_group
...
ls.check(step, {"loss": loss, "grads": bucket_sums})
```

Each lane digests its outputs on its own device (`device_digest`: two keyed sums of the 16 bit
halfwords modulo 2**31 - 1, so 24 bytes per leaf leave the device; integer sums do not depend on the
order, so equal bits give equal digests on every vendor), and the lanes exchange the digests with
an all gather. The vote is exact. With three or more lanes and a strict majority, `vote` names the
odd lanes and only they raise TS2305 (they must stop calling `check`); the majority goes on in a new process group of its own ranks. With two lanes or no strict majority every lane raises.
A change confined to one halfword always changes the digest (the key of each position is a unit
modulo the prime); `test_device_digest_sees_every_single_bit_flip` flips every bit of float32,
float16 and int8 tensors. For changes spread over many halfwords the digest is a checksum, not a
proof; the in process guard compares every bit.

`Lockstep(every=k)` exchanges digests only at steps that are multiples of k (a skipped step costs
nothing and returns None). A fault in carried state (parameters, optimizer state) persists and is
seen at the next checked step, at most k - 1 steps late; a fault that touches only the values of a
skipped step (that step's loss, say) is never exchanged. That is the blind spot of a sparse check. `report()` / `stats` give the steps checked and skipped, the seconds spent
digesting and exchanging, the seconds per check and every detection (step, odd lanes, leaves).

`scripts/live_lockstep.py` runs the lanes on a compiled training step (an MLP, or the Llama presets
of scripts/bench_train_llama.py up to the 94M one): rank 0's initial state broadcast bit for bit,
batches from an integer hash of (seed, step), the digest of loss, gradient norm and the whole new
state voted on each checked step, an optional bit flip on one lane after a chosen step. Each lane
writes a JSON record: the step the flip was found at, the lanes named, the detection latency in steps
and seconds, and the cost (seconds per check over the median step time). `--spawn N` starts N local
lanes (gloo over a file store); lanes on other machines read RANK, WORLD_SIZE, MASTER_ADDR and
MASTER_PORT.

Tested on CPU with gloo: three lanes, one flipping one bit at step 2, the two others continue and
name it; two lanes, both refuse; three lanes checking every second step, where a value differing on
step 3 alone is never exchanged and the report counts checks, skips and seconds; the driver on 3
local lanes naming the flipped one
(`tests/test_live.py`, marked slow).

## Errors

| code | when |
|---|---|
| TS2300 | the twin of a checked call gave other bits; under refuse nothing is returned |
| TS2301 | the lane is fenced after `strikes` differences |
| TS2302 | the primary call changed its own inputs (use `clone_inputs=True`) |
| TS2303 | a value in a compared tree has no defined bits |
| TS2304 | warning: under alarm, a twin differed and the primary result was returned |
| TS2305 | lockstep lanes gave different digests |
| TS2306 | a policy setting is out of range (also `Lockstep(every=)` below 1) |

## What is not claimed, and what needs an owner decision

* No certification authority accepts exact voting across vendors today. This is a capability, not
  a certified redundancy scheme.
* A twin on the same lane does not see a fault that repeats on every run of that lane (a broken
  unit computing the same wrong answer twice); a twin on another lane does.
* Measured on the L40S 2026-12-16 (section "Cost" above): the cost and detection latency and a 94M Llama lockstep on one GPU. Not measured yet: the 94M Llama
  training step on two GPUs of different vendors. The tests are written and owed
  ([OWED_GPU.md](../OWED_GPU.md), "Live checks").
* Left for an owner decision, not built: making any check beyond the first call a default ("Checking
  beyond the first call": opt in first, default only after the overhead is measured on the ranking
  machine), and any tolerance or threshold vote for lanes that cannot give equal bits (the "named
  tolerance lane" decision). The per call checksums with a derived tolerance (item 11b) are built,
  opt in, as their own switch: [CHECKSUMS.md](CHECKSUMS.md). Their tolerances are proven bounds,
  not fitted thresholds, so they need no tolerance decision; they see large faults only.
