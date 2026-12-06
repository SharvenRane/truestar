"""conv_bwd._Run's direct C launch on a Triton whose C launch takes another parameter list.

Triton 3.9 (torch 2.15) passes the kernel arguments to its C launch as one tuple, 16 parameters in
all; the direct call written for 3.6 / 3.7 passes them spread out, and the C function refuses it
with a TypeError before launching (seen on the H100 with torch 2.15: 124 failures in
tests/test_conv_bwd_native.py). The planned call then keeps Triton's own launcher for that binary."""
from truestar.compiler.conv_bwd import _Run


class _CLaunch16:
    """Triton 3.9's C launch: exactly 16 positional arguments, else TypeError, nothing launched."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *a):
        if len(a) != 16:
            raise TypeError(f"function takes exactly 16 arguments ({len(a)} given)")
        self.calls += 1


class _Launcher:
    global_scratch_size = 0
    profile_scratch_size = 0
    launch_cooperative_grid = False
    launch_pdl = False

    def __init__(self):
        self.launch = _CLaunch16()
        self.calls = []

    def __call__(self, gx, gy, gz, stream, function, kernel_metadata, launch_metadata, enter, exit_, *args):
        self.calls.append(args)


class _Kernel:
    function = 7
    packed_metadata = ()

    def __init__(self):
        self.run = _Launcher()


class _Fn:
    arg_names = ["a", "n", "m", "BLOCK"]

    def __init__(self):
        self.kernel = _Kernel()
        self.first = []

    def __getitem__(self, grid):
        def call(*vals, **meta):
            self.first.append(vals)
            return self.kernel
        return call


class _Buf:
    def __init__(self, p):
        self.p = p

    def data_ptr(self):
        return self.p


def test_a_refused_direct_launch_falls_back_to_tritons_launcher():
    fn = _Fn()
    r = _Run(fn, (4,), ("a", 9, 5), {"BLOCK": 64})
    bufs = {"a": _Buf(4096)}
    r(bufs, (0, 0, True))                 # first call: fn[grid](...) compiles and records the binary
    assert len(fn.first) == 1
    r(bufs, (0, 0, True))                 # the direct C launch refuses; Triton's launcher launches
    r(bufs, (0, 0, True))                 # and keeps launching, without retrying the direct call
    assert fn.kernel.run.calls == [(4096, 9, 5, 64), (4096, 9, 5, 64)]
    assert fn.kernel.run.launch.calls == 0
    assert len(fn.first) == 1
