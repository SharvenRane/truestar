"""Test helper: a kernel this GPU's shared memory cannot hold with the same bits is refused with TS700
(compiler._fit_shared, attention_bwd._fitted). A test whose subject is something else may skip on that
refusal only where it is EXPECTED: a shared memory refusal (.shared = (need, limit))
whose limit is this very GPU's shared memory per block and is below a T4's 64 KiB, the smallest any
supported GPU (sm_75 and up) has and the size the sm_75 tiles are made for. On every supported GPU,
the PC and a T4 included, a TS700 therefore fails the test instead of skipping it."""
import contextlib

import pytest

T4_SMEM = 64 * 1024


def _smem_per_block(device) -> int:
    import torch
    pr = torch.cuda.get_device_properties(device)
    return int(getattr(pr, "shared_memory_per_block_optin", 0) or pr.shared_memory_per_block)


def expected_shared_refusal(e, device) -> bool:
    shared = getattr(e, "shared", None)
    if not shared:
        return False
    need, limit = shared
    return need > limit and limit < T4_SMEM and limit == _smem_per_block(device)


@contextlib.contextmanager
def skip_if_shared_memory_short(device="cuda"):
    from truestar.kernel.triton_backend import ConfigResourceError
    try:
        yield
    except ConfigResourceError as e:
        if expected_shared_refusal(e, device):
            pytest.skip(f"this GPU's shared memory is too small for a kernel's fixed tiles: {str(e)[:300]}")
        raise
