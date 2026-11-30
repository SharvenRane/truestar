"""overlap='auto' (the default of truestar.train_step): gradient sums start from the backward launch loop
only when the gradients fill two or more buckets. With one bucket nothing can start before the
backward pass ends, and the hook would cost the backward pass its CUDA graphs."""

from types import SimpleNamespace

import pytest
import torch

from truestar.fitting import FitError, Step
from truestar.parallel.native import BucketSum


def _sums(sizes, cap):
    comm = SimpleNamespace(world=2, all_reduce=lambda t, g, what: t)
    s = BucketSum(comm, cap, 1)
    s.setup(torch.zeros(()), [torch.zeros(n) for n in sizes])
    return s


def test_auto_overlaps_only_with_two_or_more_buckets():
    auto = SimpleNamespace(overlap="auto")
    mlp = _sums([64 * 1024, 1024, 1024 * 1024, 1024, 10 * 1024, 10], 25 << 20)     # 4.4 MB: one bucket
    assert len(mlp.buckets) == 1 and not Step._overlap_on(auto, mlp)
    big = _sums([8 << 20, 8 << 20], 25 << 20)                                     # 64 MB: two buckets
    assert len(big.buckets) == 2 and Step._overlap_on(auto, big)
    assert Step._overlap_on(SimpleNamespace(overlap=True), mlp)
    assert not Step._overlap_on(SimpleNamespace(overlap=False), big)
    assert not Step._overlap_on(auto, SimpleNamespace())          # sharded sums: one buffer


def test_overlap_must_be_a_bool_or_auto():
    import inspect
    from truestar import train_step
    assert inspect.signature(train_step).parameters["overlap"].default == "auto"
    with pytest.raises(FitError):
        Step.__init__(object.__new__(Step), _native_loss(), _adamw(), overlap="sometimes")


def _adamw():
    from truestar import optim
    return optim.AdamW(lr=1e-3)


def _native_loss():
    import truestar
    from truestar import Tensor, nn
    net = nn.Linear(4, 2)
    globals().update(Tensor=Tensor, nn=nn, net=net)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 4], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)
    return loss


def test_bucket_start_points_follow_the_arrival_order():
    s = _sums([4 << 20, 4 << 20, 4 << 20], 25 << 20)        # pieces 2, 1 | 0, loss
    assert [[i for i, _, _ in m] for m in s.buckets] == [[2, 1], [0, -1]]
    s.begin()
    for i in (2, 1, 0, -1):         # reverse parameter order: bucket 0 at half the pieces
        s.add(0, i, torch.zeros(4 << 20) if i >= 0 else torch.zeros(()))
    assert s.start_points() == [0.5, 1.0]
    s.arrival = [0, -1, 2, 1]       # the late bucket's pieces first: bucket 0 waits for the end
    assert s.start_points() == [1.0, 1.0]
