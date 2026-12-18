# Exact replay of agent runs and zero spread evals

Written 2026-12-16 (row 05-06). Code: `src/truestar/agentlog.py`, `src/truestar/evalcert.py`
(`spread`); tests: `tests/test_agentlog.py`.

An agent run against a hosted model cannot be replayed exactly: the same prompt at temperature 0
can give other tokens from one call to the next, so a failed run cannot be stepped through again
and an eval score carries run to run noise. A Truestar serve engine gives a request the same tokens and
logprob bits whatever it is batched with ([SERVE.md](SERVE.md), [BITS_SCOPE.md](BITS_SCOPE.md)),
so a recorded agent run can be rerun step by step and compared byte for byte.

## Record an agent run

`truestar.agentlog.AgentLog` wraps a model and records every call of the run in an append only
log (JSON lines):

* the header: the contract the run was made under (Truestar version, kernel set ID and effective
  ID of [`truestar.kernelset`](api/truestar_kernelset.md)) and the model identity (weights sha256,
  config, executor, dtype);
* a model call: the request (prompt token ids, `max_tokens`, `temperature`, `top_p`, `seed`,
  `stop_ids`) and the reply as exact bytes: the token ids as int64 and their float64 logprobs;
* a tool call: the tool name, its JSON arguments and its output as exact bytes (text or not).

Every step holds the sha256 of its bytes and a chain hash over the header and every step before
it. The agent calls `log.model(...)` and `log.tool(name, args, fn)` where it would call the model
and the tool; `fn` runs once while recording.

```python
from truestar import agentlog
from truestar.serve import TinyLM, config

MODEL_FILE = '''
from truestar import agentlog
from truestar.serve import TinyLM, config

def get_replay_model():
    return agentlog.EngineModel(TinyLM(config("tiny")), "reference")
'''
open("agent_model.py", "w").write(MODEL_FILE)


def agent(session):
    answer = session.model("Q: 2+3?", max_tokens=6, temperature=0.8, seed=7)
    result = session.tool("calculator", {"expr": "2+3"}, lambda: b"5")
    return session.model(answer["tokens"] + list(result), max_tokens=4, seed=8)


model = agentlog.EngineModel(TinyLM(config("tiny")), "reference")
with agentlog.AgentLog.create("run.tslog", model) as log:
    agent(log)

assert agentlog.check("run.tslog", model)["status"] == "reproduced"
assert agentlog.replay_agent("run.tslog", agent, model)["status"] == "reproduced"
```

`EngineModel` wraps a serve engine (`"reference"` is the float64 interpreter, `"cpu"` and
`"cuda"` the compiled float32 step). `ProgramModel(fn, identity)` wraps a compiled program or a
native function instead: a request is its input tensors as bytes, a reply its output tensors as
bytes.

## Replay it

Two ways, both refuse before anything runs when the log was made under another kernel set, other
bit settings or another Truestar version (TS2741, the field named) or with another model (TS2742):

* `agentlog.check(path, model)` reruns every logged model request through Truestar and compares
  the reply bytes. Tool outputs are never executed again; their bytes are checked against their
  sha256 and the chain.
* `agentlog.replay_agent(path, agent, model)` reruns the agent program itself against an
  `AgentReplay` session: a model call is rerun and compared, a tool call returns the logged bytes
  and its `fn` is not called, and a call the log does not hold at that step (another tool,
  other arguments, another seed, a missing or an extra step) is named (TS2745).

```
truestar agentlog check run.tslog --model agent_model.py
truestar agentlog check run.tslog
```

The first line replays (exit 0 and `REPRODUCED (TS2746)` when every reply has the logged bytes, exit
1 with the first divergent step otherwise); without `--model` the second checks integrity and
contract only. `--compare-anyway` replays across a contract or model difference and lists it in
the report. `--format agent` prints one JSON document.

What a report names, as the tests show it:

| change | result |
|---|---|
| one byte of a tool output edited | `tampered`, TS2743 at that step |
| a step removed | `tampered`, TS2743 at the step after it |
| a model reply edited with its sha256 and chain recomputed | `divergent`, TS2744 at that step, with the token index and `logprob bits` (or the output and element of a program) |
| the agent asks for another tool argument or seed | TS2745 at that step |
| another kernel set ID or Truestar version here | refused, TS2741 |
| other weights | refused, TS2742; with `compare_anyway` the first model step diverges |

A log is not signed: the chain finds an edit, not a forger who rewrites every hash after it. Trust
comes from the replay, which reruns the model.

## Zero spread evals

`truestar evalcert spread` runs an evaluation harness (the `eval.py` of
[EVAL_CERT.md](EVAL_CERT.md)) several times at every batch size, with the torch seed set before
every pass and the examples in their fixed order, and compares every sample's output bits with the
first pass. The spread is exactly 0 (TS2750) when every bit agrees; otherwise the first sample that
moved is named with its run and batch size, with the spread of every metric (TS2751, exit 1).

```
truestar evalcert spread eval.py --device cpu --runs 3 --batch-sizes 1,7
truestar evalcert run eval.py -o cert.json --device cpu --batch-sizes 1,7 --runs 2 --agent-log run.tslog
```

`evalcert run --runs N` records the same spread in the certificate's evidence and writes the
certificate only when the spread is 0 (unless `--allow-variant`); `--agent-log` puts the log's
sha256, last chain hash and step count in the certificate, inside its `certificate_id`.

Measured on a CPU (tests/test_agentlog.py): the compiled 12 to 32 to 5 classifier of 40 samples
gives spread 0 over 3 runs at batch sizes 1 and 7 (6 passes, one outputs hash). An eager model
that adds noise from an operating system seed to samples 13 to 19 gives nonzero spread over 2 runs
at batch sizes 1 and 7, with sample 13 named and 7 samples moved in each of the 3 passes compared.

## Scope

* Replay keeps the bits where [BITS_SCOPE.md](BITS_SCOPE.md) says they are kept: the serve engine
  across batch, prefix cache and chunking, compiled programs in deterministic mode across batch
  sizes on a CPU. The tests replay on the machine that recorded; a replay on another machine
  keeps the bits only on the rows BITS_SCOPE.md measures.
* The model calls rerun here; the agent's own logic must be deterministic for `replay_agent` (no
  clock, no input that is not logged).
* `evalcert spread` runs its passes in one process; a new process is the row of BITS_SCOPE.md that
  covers a cold or warm compile cache.
