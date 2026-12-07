"""Multi node readiness of `truestar launch` (item 40): two launchers on this machine stand in for two
nodes with two ranks each (world 4), meeting at rank 0's address on a real network interface (not the
loopback), over gloo on CPU processes. Each job must end bitwise equal to the one launcher job of
four ranks: the same parameters and optimizer state, gathered on rank 0.

* the global ranks follow node rank * ranks per node + local rank, and the job trains as one;
* a rank of node 1 that crashes ends that node's ranks; node 0's ranks fail at their next collective
  (the collective timeout), both launchers restart, the ranks meet again at the same address and the
  job resumes from the last checkpoint every replica finished, bitwise the uninterrupted job.
"""

import os
import sys
import threading
import time

import pytest
import torch

from truestar.parallel import launch as L

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(os.path.dirname(HERE), "scripts", "launch_job.py")

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")


def _host_ip():
    """This machine's address on its outward route (no packet is sent), or None (no network)."""
    from truestar.parallel.devices import route_ip

    for probe in ("192.0.2.1", "8.8.8.8"):
        try:
            ip = route_ip(probe)
        except Exception:  # noqa: BLE001
            ip = None
        if ip and not ip.startswith("127."):
            return ip
    return None


def _job(out, *extra):
    return [sys.executable, JOB, "--out", str(out), "--base-world", "4", *[str(e) for e in extra]]


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(HERE), "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


# Every launcher attempt here ends within ATTEMPT_S (its ranks are stopped and, on Windows, killed with
# the launcher's job object), and each test within its pytest timeout, so a hang fails one test instead
# of holding a suite lane (12-02: 8 rank processes of the crash test ran 19+ min on the PC).
ATTEMPT_S = 240


def _final(out):
    return torch.load(os.path.join(str(out), "final.pt"), weights_only=False)


def _same(a, b):
    assert a["step"] == b["step"]
    for x, y in zip(a["params"], b["params"]):
        assert torch.equal(x, y)
    assert sorted(a["opt"]) == sorted(b["opt"])
    for s in a["opt"]:
        for x, y in zip(a["opt"][s], b["opt"][s]):
            assert torch.equal(x, y)


def _two_nodes(out, master, *extra, max_restarts=0, join_s=None):
    res, logs = {}, {0: [], 1: []}

    def node(r):
        res[r] = L.launch(_job(out, *extra), 2, nnodes=2, node_rank=r, master=master, env=_env(),
                          max_restarts=max_restarts, log=logs[r].append, attempt_timeout=ATTEMPT_S)
    th = [threading.Thread(target=node, args=(r,), daemon=True) for r in (0, 1)]
    for t in th:
        t.start()
    end = time.monotonic() + (join_s if join_s is not None else (max_restarts + 1) * (ATTEMPT_S + 30))
    for t in th:
        t.join(max(0.0, end - time.monotonic()))
    assert not any(t.is_alive() for t in th), logs
    return res, logs


@needs_gloo
@pytest.mark.timeout(1200)
def test_two_nodes_of_two_ranks_meet_on_a_network_address_and_train_as_one_job(tmp_path):
    ip = _host_ip()
    if ip is None:
        pytest.skip("no network interface besides the loopback")
    from truestar.parallel.devices import free_port

    whole = tmp_path / "whole"
    att = L.launch(_job(whole, "--steps", 3), 4, env=_env(), log=lambda m: None, attempt_timeout=ATTEMPT_S)
    assert att[-1].ok
    env_out = tmp_path / "env"
    master = f"{ip}:{free_port(ip)}"
    res, logs = _two_nodes(env_out, master, "--steps", 1, "--env-only")
    import json
    got = {}
    for r in range(4):
        with open(env_out / f"env-{r}.json") as f:
            got[r] = json.load(f)
    assert [got[r]["LOCAL_RANK"] for r in range(4)] == ["0", "1", "0", "1"]
    assert all(got[r]["WORLD_SIZE"] == "4" and got[r]["TRUESTAR_MASTER"] == master for r in range(4))
    two = tmp_path / "two"
    res, logs = _two_nodes(two, f"{ip}:{free_port(ip)}", "--steps", 3)
    assert all(res[r][-1].ok for r in (0, 1)), logs
    b = _final(two)
    assert b["world"] == 4
    _same(_final(whole), b)


@needs_gloo
@pytest.mark.timeout(1500)
def test_a_crash_on_one_node_restarts_both_nodes_from_the_last_checkpoint_bitwise(tmp_path):
    ip = _host_ip()
    if ip is None:
        pytest.skip("no network interface besides the loopback")
    from truestar.parallel.devices import free_port

    whole = tmp_path / "whole"
    att = L.launch(_job(whole, "--steps", 4), 4, env=_env(), log=lambda m: None, attempt_timeout=ATTEMPT_S)
    assert att[-1].ok
    crash = tmp_path / "crash"
    # global rank 2 = node 1, local rank 0; node 0's ranks wait at most --timeout s for it
    res, logs = _two_nodes(crash, f"{ip}:{free_port(ip)}", "--steps", 4, "--crash-at", 2, "--crash-rank", 2,
                           "--timeout", 30, max_restarts=2)
    assert all(res[r][-1].ok for r in (0, 1)), logs
    assert res[1][0].failed_rank == 2 and res[1][0].codes[0] == 3, logs
    assert len(res[0]) >= 2, logs      # node 0 restarted too
    b = _final(crash)
    assert b["step"] == 4 and b["restart"] >= 1
    _same(_final(whole), b)


@needs_gloo
@pytest.mark.timeout(300)
def test_a_collective_on_the_jobs_group_waits_the_jobs_timeout_not_torchs_thirty_minutes(tmp_path):
    """join_from_env's group of all ranks (and every group truestar makes after a join) carries the
    job's timeout. It used to be a torch new_group without one, 30 minutes for gloo: on Windows a
    rank whose peer died waited that long in every collective (gloo reports no error there), so the
    crash test's --timeout 30 never fired. Here a peer that stays alive and never joins the second
    all_gather must end rank 0's wait within a few timeouts of 5 s."""
    out = tmp_path / "waited.json"
    helper = os.path.join(HERE, "_subgroup_wait.py")
    res = L.launch([sys.executable, helper, str(out), "5"], 2, env=_env(), log=lambda m: None, attempt_timeout=120,
                   grace=2)
    import json
    with open(out) as f:
        got = json.load(f)
    assert got["error"] is not None and got["waited"] < 45, (got, res[-1])


@pytest.mark.timeout(120)
def test_an_attempt_past_its_timeout_is_stopped_and_every_rank_process_ends(tmp_path):
    """launch(attempt_timeout=S): ranks still running after S seconds are stopped, the attempt counts
    as failed (timed_out), and no rank process (nor, on Windows, a process a rank started) outlives
    the call."""
    pids = tmp_path / "pids"
    pids.mkdir()
    code = ("import os, subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']); "
            f"open(os.path.join({str(pids)!r}, str(os.getpid())), 'w').write(str(c.pid)); time.sleep(600)")
    t0 = time.monotonic()
    att = L.launch([sys.executable, "-c", code], 2, env=_env(), log=lambda m: None, attempt_timeout=8, grace=1,
                   max_restarts=1)
    took = time.monotonic() - t0
    # a timed out attempt is a hang of the job: no rank is blamed
    assert len(att) == 2 and all(a.timed_out and a.failed_rank is None and not a.ok for a in att), att
    assert took < 60, took
    deadline = time.monotonic() + 10
    started = [int(p.name) for p in pids.iterdir()]
    if sys.platform == "win32":
        started += [int(p.read_text()) for p in pids.iterdir()]   # the ranks' own children end with them
    assert started
    while time.monotonic() < deadline and any(_alive(p) for p in started):
        time.sleep(0.2)
    alive = [p for p in started if _alive(p)]
    for p in alive:
        _kill(p)
    assert not alive, alive


def _alive(pid):
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _kill(pid):
    import signal
    import subprocess

    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    else:
        os.kill(pid, signal.SIGKILL)


@needs_gloo
@pytest.mark.timeout(1200)
def test_a_first_step_slower_than_the_job_timeout_on_one_rank_does_not_fail_the_job(tmp_path):
    """global rank 2 (node 1) starts its first step 150 s after the others (a cold compile or a
    slow load there), with the job's collective timeout at 120 s. The replicas meet before the first
    collective with the first call wait, so the job ends as the uninterrupted one, bitwise, in one
    attempt; before, the others' first all gather failed at 120 s."""
    ip = _host_ip()
    if ip is None:
        pytest.skip("no network interface besides the loopback")
    from truestar.parallel.devices import free_port

    whole = tmp_path / "whole"
    att = L.launch(_job(whole, "--steps", 2), 4, env=_env(), log=lambda m: None, attempt_timeout=ATTEMPT_S)
    assert att[-1].ok
    slow = tmp_path / "slow"
    res, logs = _two_nodes(slow, f"{ip}:{free_port(ip)}", "--steps", 2, "--slow-first", 150, "--crash-rank", 2,
                           "--timeout", 120, "--times", join_s=ATTEMPT_S + 120)
    assert all(len(res[r]) == 1 and res[r][-1].ok for r in (0, 1)), logs
    import json
    t = {r: json.load(open(slow / f"times-{r}-0.json")) for r in range(4)}
    assert t[2]["step_start"] - t[0]["joined"] > 140, t      # the skew really was longer than the job timeout
    b = _final(slow)
    assert b["step"] == 2
    _same(_final(whole), b)


@needs_gloo
@pytest.mark.timeout(600)
def test_a_rank_that_dies_before_its_first_step_still_fails_the_job_within_the_job_timeout(tmp_path):
    """The first step meeting waits long for a slow replica but not for a dead one: global rank 2 exits
    before its first step, its node's launcher stops node 1, and node 0's ranks, waiting at the meeting,
    see rank 2's heartbeat stop and fail within a few job timeouts (20 s), not the first call wait."""
    ip = _host_ip()
    if ip is None:
        pytest.skip("no network interface besides the loopback")
    from truestar.parallel.devices import free_port

    dead = tmp_path / "dead"
    t0 = time.monotonic()
    res, logs = _two_nodes(dead, f"{ip}:{free_port(ip)}", "--steps", 2, "--die-first", "--crash-rank", 2,
                           "--timeout", 20, join_s=ATTEMPT_S + 60)
    took = time.monotonic() - t0
    assert res[1][-1].failed_rank == 2 and res[1][-1].codes[0] == 3, logs
    assert not res[0][-1].ok and not res[0][-1].timed_out, logs      # failed by itself, not by the deadline
    assert took < 150, (took, logs)


def test_a_rank_lets_go_of_a_store_where_its_node_holds_another_attempt(monkeypatch, tmp_path):
    """every rank records (node, attempt) in the store it joins; a store where its node already
    holds another attempt (an attempt that crashed during the rendezvous, before the started mark) is
    an old one, and the rank does not join it."""
    import torch.distributed as dist

    from truestar.parallel import devices as D

    store = dist.FileStore(str(tmp_path / "store"), 1)
    monkeypatch.setenv("TRUESTAR_LOCAL_WORLD", "2")
    monkeypatch.setenv("TRUESTAR_RESTART", "0")
    assert D._claim_node_attempt(store, 2) and D._claim_node_attempt(store, 3)    # node 1, attempt 0
    assert D._claim_node_attempt(store, 0)                                        # node 0, attempt 0
    monkeypatch.setenv("TRUESTAR_RESTART", "1")
    assert not D._claim_node_attempt(store, 2) and not D._claim_node_attempt(store, 3)
    assert D._claim_node_attempt(dist.FileStore(str(tmp_path / "fresh"), 1), 2)    # a fresh store takes it
    monkeypatch.delenv("TRUESTAR_RESTART")
    assert D._claim_node_attempt(store, 2)              # outside truestar launch nothing is claimed


@needs_gloo
@pytest.mark.timeout(600)
def test_a_rank_that_hangs_before_its_first_step_fails_the_job_within_the_hang_timeout(tmp_path, monkeypatch):
    """global rank 2 hangs before its first step; its process lives and its heartbeat thread
    beats, so the dead rank rule never fires. Its progress count (kernels compiled, programs called,
    meetings reached) stands still, and the ranks waiting at the first step meeting fail with TS1821
    'hangs' once it stood still for TRUESTAR_HANG_TIMEOUT (30 s here), by themselves. Fail before: the
    others waited for the first call wait (6 h) until the attempt deadline stopped both nodes."""
    ip = _host_ip()
    if ip is None:
        pytest.skip("no network interface besides the loopback")
    from truestar.parallel.devices import free_port

    monkeypatch.setenv("TRUESTAR_HANG_TIMEOUT", "30")
    hung = tmp_path / "hung"
    t0 = time.monotonic()
    res, logs = _two_nodes(hung, f"{ip}:{free_port(ip)}", "--steps", 2, "--hang-first", "--crash-rank", 2,
                           "--timeout", 20, join_s=ATTEMPT_S + 60)
    took = time.monotonic() - t0
    for r in (0, 1):
        assert not res[r][-1].ok and not res[r][-1].timed_out, (r, logs)     # failed by itself, not the deadline
    assert res[1][-1].failed_rank == 3, logs           # node 1's waiting rank failed; the hung rank 2 was stopped
    assert took < 170, (took, logs)


def test_a_rank_lets_go_of_a_store_another_attempt_of_the_job_opened(monkeypatch, tmp_path):
    """rank 0 marks the store it opens with its attempt (TRUESTAR_RESTART). A rank of another
    attempt does not join it, even when its node never claimed anything there (a node that crashed
    before claiming); a store not marked yet is not joined either (rank 0 marks it as it opens it).
    Fail before: no attempt mark, so a restarted node joined the old attempt's group."""
    import torch.distributed as dist

    from truestar.parallel import devices as D

    store = dist.FileStore(str(tmp_path / "store"), 1)
    monkeypatch.setenv("TRUESTAR_LOCAL_WORLD", "2")
    monkeypatch.setenv("TRUESTAR_RESTART", "1")
    assert not D._same_attempt(store)                   # not marked yet
    store.set(D._ATTEMPT_KEY, "0")                      # an attempt 0 store, node 1 never claimed in it
    assert not D._same_attempt(store)
    monkeypatch.setenv("TRUESTAR_RESTART", "0")
    assert D._same_attempt(store) and D._claim_node_attempt(store, 2)
    plain = dist.FileStore(str(tmp_path / "plain"), 1)
    plain.set(D._ATTEMPT_KEY, "")                       # rank 0 outside truestar launch
    assert D._same_attempt(plain)
    monkeypatch.delenv("TRUESTAR_RESTART")
    assert D._same_attempt(store)                       # outside truestar launch nothing is compared


def test_the_meeting_tells_a_hung_member_from_a_working_one_and_a_dead_one(monkeypatch, tmp_path):
    """a review finding, the rule itself on a store: a member whose heartbeat moves and whose progress moves is
    working; one whose heartbeat moves but whose progress stands still past the hang timeout, and
    that has not reached the meeting, hangs; one whose heartbeat stops is dead. A member already at
    the meeting is never judged hung (waiting is no work)."""
    import torch.distributed as dist

    from truestar.parallel import devices as D

    monkeypatch.setenv("TRUESTAR_HANG_TIMEOUT", "2")
    monkeypatch.setattr(D, "_GROUP_TIMEOUT", None)
    store = dist.FileStore(str(tmp_path / "store"), 1)
    base = "truestar/rdv/0,1,2,3/1"
    beats = D._Beats(store, (0, 1, 2, 3), 0, base)
    beats.limit = 3.0
    store.set(f"{base}/at/3", "1")                      # rank 3 waits at the meeting
    for m in (1, 2, 3):
        store.add(f"truestar/beat/{m}", 1)
        store.set(f"truestar/progress/{m}", "5")
    got, t0 = None, time.monotonic()
    while got is None and time.monotonic() - t0 < 10:
        for m in (1, 2, 3):
            store.add(f"truestar/beat/{m}", 1)          # every heartbeat moves
        store.set("truestar/progress/1", str(int(time.monotonic() * 10)))     # rank 1 works
        beats.next = 0.0
        got = beats.silent()
        time.sleep(0.2)
    assert got is not None and got[0] == 2 and got[2] == "hung" and 2.0 < got[1] < 4.0, got
    beats2 = D._Beats(store, (0, 1), 0, base)
    beats2.limit = 1.0
    got, t0 = None, time.monotonic()
    while got is None and time.monotonic() - t0 < 10:           # rank 1's heartbeat stops now
        beats2.next = 0.0
        got = beats2.silent()
        time.sleep(0.2)
    assert got is not None and got[0] == 1 and got[2] == "dead", got


def test_a_stall_of_the_waiting_rank_itself_is_not_silence_of_the_others(monkeypatch, tmp_path):
    """The dead rank rule counts only time the waiting rank watched. On the shared CPU test box a
    host out of memory stalled both ranks of tests/test_first_step_meeting.py at once; the first look
    of rank 0 after the stall saw rank 1's count unchanged and judged it dead ("no heartbeat for 57 s",
    job timeout 10 s) although rank 1 beat again a moment later. A fake clock replays it: rank 1
    beats every second, then neither rank runs for 30 s, then rank 1 beats again. Fail before: the
    first look after the stall returned (1, 30.0, "dead"). A rank that really stops is still judged
    dead after the job timeout of watching, and silence watched before a stall still counts."""
    import types

    import torch.distributed as dist

    from truestar.parallel import devices as D

    clock = [100.0]
    monkeypatch.setattr(D, "time", types.SimpleNamespace(monotonic=lambda: clock[0], time=time.time,
                                                         sleep=time.sleep))
    monkeypatch.setattr(D, "_GROUP_TIMEOUT", None)
    store = dist.FileStore(str(tmp_path / "store"), 1)
    beat = "truestar/beat/1"
    beats = D._Beats(store, (0, 1), 0, "truestar/rdv/0,1/1")
    beats.limit = 10.0

    def look(seconds=1.0, beat_too=False):
        clock[0] += seconds
        if beat_too:
            store.add(beat, 1)
        beats.next = 0.0
        return beats.silent()

    store.add(beat, 1)
    for _ in range(5):
        assert look(beat_too=True) is None          # rank 1 beats while rank 0 watches
    assert look(30.0) is None                       # the host stalled both: nobody beat, nobody looked
    assert look(beat_too=True) is None              # rank 1 runs again and beats
    looks, got = 0, None
    while got is None and looks < 30:               # now rank 1 stops for good, rank 0 watches every second
        looks, got = looks + 1, look()
    assert got == (1, 11.0, "dead") and looks == 11, (got, looks)

    beats2 = D._Beats(store, (0, 1), 0, "truestar/rdv/0,1/2")
    beats2.limit = 10.0
    beats = beats2
    assert look(beat_too=True) is None
    for _ in range(6):
        assert look() is None                       # 6 s of watched silence
    assert look(30.0) is None                       # a stall: 1 s of it counts (one look period), 7 s
    looks, got = 0, None
    while got is None and looks < 30:
        looks, got = looks + 1, look()
    assert got == (1, 11.0, "dead") and looks == 4, (got, looks)
