"""Bitwise on policy RL on Truestar's own programs (docs/ONPOLICY.md).

One model definition (the native ``truestar.models.DecoderLM``) serves the trainer and the sampler:

    from truestar import onpolicy
    pm = onpolicy.PolicyModel(model, device="cuda")       # compiled programs for both roles
    rolls = pm.generate(params, prompts, 16, temperature=0.8, top_p=0.9, seed=1, version=clock.current)
    lps = pm.score(params, rolls)                          # bitwise equal to every roll.logprobs

The sampler prefills left padded prompts (in pieces if asked) into a KV cache and decodes the rows in
lockstep; the trainer runs one teacher forced forward of the right padded batch. Each generated token
carries its logprob under the sampling mask it was drawn from (temperature, top k, top p), the
experts every routed layer chose for it, and the policy version (a parameter digest and a counter).
``PolicyClock`` refuses stale or foreign samples (TS1830, TS1831), ``DeltaSender`` and
``apply_delta`` move only the changed bytes of the weights to the sampler, hash checked (TS1832),
``tp`` runs the row parallel layers as fixed segment trees so TP 2 and TP 4 equal TP 1 bitwise,
``gather_tp`` and ``gather_experts`` assemble sharded and expert parallel weights into the one tree a
sampler runs (replicas checked bitwise, TS1834), and ``RolloutPool`` drives ``truestar serve --rollout``
servers: weight syncs over HTTP to every server, prompts split over them, the same bits as one server.

Names are imported on first use.
"""

_LAZY = {
    "PolicyModel": "programs", "Rollout": "programs", "rollouts_equal": "programs",
    "policy_logprobs": "sampling", "sampling_mask": "sampling", "draw": "sampling", "pack_mask": "sampling",
    "unpack_mask": "sampling",
    "PolicyVersion": "version", "PolicyClock": "version", "PolicyError": "version", "param_digest": "version",
    "DeltaSender": "delta", "Delta": "delta", "apply_delta": "delta", "full_bytes": "delta", "full_delta": "delta",
    "pack_delta": "wire", "unpack_delta": "wire",
    "RolloutClient": "pool", "RolloutPool": "pool", "RolloutError": "pool",
    "gather_tp": "gather", "gather_experts": "gather", "shard_experts": "gather", "GatherError": "gather",
    "tree_sum": "tp", "TPPolicy": "tp", "tp_generate": "tp", "tp_score": "tp",
}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    from .._suggest import missing

    raise missing(__name__, name, __all__)
