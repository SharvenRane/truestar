"""Benchmarks across several machines (scripts/multinode_ranks.py, used by scripts/bench_dist_scaling.py
and scripts/native_dp_bench.py): where the ranks go, how a remote rank is started, which sides run at a
world size their unit count does not divide, and a job of two "hosts" end to end on one machine (the
remote shell is a local shell), bitwise equal to one process accumulating every replica."""

import importlib.util
import os
import shutil
import socket
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import multinode_ranks as MN  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_for_multinode_test", os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_placement_is_node_major_and_small_jobs_stay_on_the_first_host():
    hosts = ["10.0.0.1", "10.0.0.2"]
    assert MN.placement(8, hosts, 4) == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
    assert MN.placement(4, hosts, 4) == [(0, i) for i in range(4)]
    assert MN.nodes_used(4, hosts, 4) == 1 and MN.nodes_used(8, hosts, 4) == 2 and MN.nodes_used(5, hosts, 4) == 2
    with pytest.raises(ValueError):
        MN.placement(9, hosts, 4)
    with pytest.raises(ValueError):
        MN.placement(2, hosts, 0)
    five = ["a", "b", "c", "d", "e"]
    assert MN.placement(8, five, "4,1,1,1,1") == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (4, 0)]
    assert MN.placement(5, five, [4, 1, 1, 1, 1])[-1] == (1, 0)
    assert MN.capacity(five, "4,1,1,1,1") == 8 and MN.capacity(hosts, "4") == 8
    assert MN.nodes_used(6, five, "4,1,1,1,1") == 3
    with pytest.raises(ValueError):
        MN.placement(9, five, "4,1,1,1,1")
    with pytest.raises(ValueError):
        MN.placement(2, five, "4,1")
    assert MN.init_url(hosts, 29568) == "tcp://10.0.0.1:29568"
    assert MN.init_url(["fe80::1"], 7) == "tcp://[fe80::1]:7"
    assert MN.parse_hosts(" a, b ,") == ["a", "b"] and MN.parse_hosts("") == []


def test_remote_command_quotes_every_word_and_forwards_only_the_rank_variables():
    env = {"PYTHONPATH": "/t/src", "NCCL_SOCKET_IFNAME": "ens5", "HOME": "/home/x", "SECRET_TOKEN": "s",
           "TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "1500", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    fwd = MN.forwarded_env(env)
    assert fwd == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NCCL_SOCKET_IFNAME": "ens5", "PYTHONPATH": "/t/src",
                   "TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "1500"}
    argv = MN.remote_argv("10.0.0.2", ["/v/bin/python", "/t/s.py", "--cfg", '{"d": 512}'], cwd="/t dir", env=fwd)
    assert argv[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no"]
    assert argv[-2] == "10.0.0.2"
    import shlex
    words = shlex.split(argv[-1])
    assert words[:3] == ["cd", "/t dir", "&&"]
    assert words[-4:] == ["/v/bin/python", "/t/s.py", "--cfg", '{"d": 512}']
    assert "NCCL_SOCKET_IFNAME=ens5" in words and not any(w.startswith(("HOME=", "SECRET")) for w in words)


def test_a_side_whose_units_do_not_split_sits_that_world_size_out():
    """Before: one side with units 4 skipped the whole W = 8 row, so W = 8 never ran with the default sides."""
    B = _load("bench_dist_scaling")
    sides = ["ddp", "fsdp", "truestar_u4_ovl_c50", "truestar_u8_ovl_c50", "truestar_uW_native_c1", "truestar_u8_bytes_c1"]
    assert B.side_set(sides, 8) == ["ddp", "fsdp", "truestar_u8_ovl_c50", "truestar_uW_native_c1", "truestar_u8_bytes_c1"]
    assert B.side_set(sides, 4) == sides
    assert B.side_set(["truestar_u4_ovl_c50"], 8) == []


def _rendezvous_port():
    """A port for rank 0's rendezvous that no other process of the suite picks between this probe and
    the bind. A port the kernel handed out as free (bind to 0) is in the ephemeral range, where every
    outgoing connection and every other xdist worker's probe draws too: under -n 16 another process
    took it in that window (EADDRINUSE, x86 suite of 2026-12-10, and rank 1 then waited out the
    timeout). This one is below the ephemeral ranges (Linux 32768 and up, macOS 49152 and up), in a
    block of 32 of its own per xdist worker, and free when probed."""
    w = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    first = 21000 + 32 * (int(w[2:]) if w[2:].isdigit() else 0)
    for p in range(first, first + 32):
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
        except OSError:
            continue
        finally:
            s.close()
        return p
    raise RuntimeError(f"no free port in {first} to {first + 31}")


@pytest.mark.skipif(shutil.which("sh") is None or sys.platform == "win32",
                    reason="the stand in remote shell is sh -c (POSIX)")
def test_two_hosts_on_one_machine_run_end_to_end_and_are_bitwise(tmp_path, monkeypatch):
    """native_dp_bench across two 'hosts' of one rank each (the second started through the remote shell
    prefix, here a local ``sh -c``), CPU gloo ranks meeting at tcp://127.0.0.1: the data parallel step
    and the sharded steps are bitwise one process accumulating both replicas."""
    B = _load("native_dp_bench")
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PYTHONPATH", os.path.join(ROOT, "src"))
    port = _rendezvous_port() - 2          # the bench meets at --port plus the world size (2)
    res = B.main(["--device", "cpu", "--model", "mlp", "--dim", "64", "--batch", "32", "--worlds", "2",
                  "--reps", "3", "--check-steps", "2", "--threads", "1", "--arms", "ts,ts_shard1,ts_shard2,ddp",
                  "--hosts", "127.0.0.1,127.0.0.1", "--gpus-per-node", "1", "--port", str(port),
                  "--remote-shell", "sh -c", "--join-timeout", "900", "--out", str(tmp_path / "dp.json")])
    w2 = res["w2"]
    assert "error" not in w2, w2
    assert w2["nodes"] == 2
    for arm in ("ts", "ts_shard1", "ts_shard2", "ddp"):
        assert not w2[arm]["errors"], (arm, w2[arm]["errors"])
    assert w2["bitwise_vs_one_gpu_accumulate"] is True, w2.get("max_abs_diff")
    assert w2["bitwise_vs_one_gpu_accumulate_ts_shard1"] is True, w2.get("max_abs_diff_ts_shard1")
    assert w2["bitwise_vs_one_gpu_accumulate_ts_shard2"] is True, w2.get("max_abs_diff_ts_shard2")
    assert w2["params_sha256_ts_shard1"] == w2["params_sha256_ts_shard2"]
