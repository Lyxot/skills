"""Tests for hwgate's admission control.

Each test gets its own HWGATE_STATE_DIR and a small core budget, so nothing here
touches the machine's real slots.
"""

import errno
import fcntl
import importlib.machinery
import importlib.util
import contextlib
import json
import os
import pathlib
import plistlib
import re
import signal
import subprocess
import sys
import time
import types

import pytest

HWGATE = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "hwgate"


def wait_for_barrier(gate, slot, deadline=15.0):
    barrier = gate.leases.parent / (slot + ".barrier")
    until = time.time() + deadline
    while time.time() < until:
        if barrier.exists() and not lock_is_free(barrier):
            return barrier
        time.sleep(0.05)
    raise AssertionError("no job raised the {} barrier".format(slot))


def lock_is_free(path):
    with open(path, "r+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
    return True


def hold_lease(path, seconds=30):
    """Hold a planted lease as its job would, returning once the lock is really held.

    Until then the lease looks finished, and the next admission deletes it.
    """
    holder = subprocess.Popen([sys.executable, "-c",
                               "import fcntl,sys,time; f=open(sys.argv[1]); fcntl.flock(f, fcntl.LOCK_SH);"
                               " time.sleep({})".format(seconds), str(path)])
    until = time.time() + 10
    while lock_is_free(path):
        assert time.time() < until, "the planted lease was never locked"
        time.sleep(0.02)
    return holder


SEATS = 6


def load_hwgate():
    """The script as a module, for contracts no end-to-end run can reach on demand."""
    loader = importlib.machinery.SourceFileLoader("hwgate_module", str(HWGATE))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def reserved_cores(path):
    """Cores a lease claims; a lease being written or removed claims nothing yet."""
    try:
        return int(json.loads(path.read_text()).get("cpus", 0))
    except (OSError, ValueError, TypeError):
        return 0


@pytest.fixture
def gate(tmp_path):
    """Runs hwgate against a private state dir, and cleans up what it started."""
    started = []

    hidden = ("HWGATE_", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")

    def environ(**extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(hidden)}
        env["HWGATE_STATE_DIR"] = str(tmp_path / "state")
        env["HWGATE_CPU_BUDGET"] = "8"
        # The machine's real heat would otherwise decide whether a test's job is
        # admitted at all, and the suite runs while other agents load the Mac.
        env["HWGATE_FORCE_THERMAL"] = "0"
        env["HWGATE_FORCE_BATTERY"] = "none"
        env["HWGATE_FORCE_BACKUP"] = "0"
        env["HWGATE_FORCE_PRESSURE"] = "1"
        env["HWGATE_FORCE_POWER"] = "null"
        # Once the real helper is installed, every --stable test would spin the fans up.
        env["HWGATE_FAN_CMD"] = ""
        for key, value in extra.items():
            env.pop(key, None) if value is None else env.update({key: str(value)})
        return env

    def run(*args, **extra):
        return subprocess.run(
            [sys.executable, str(HWGATE)] + list(args),
            env=environ(**extra), capture_output=True, text=True, timeout=60,
        )

    def background(*args, **extra):
        # Taken first: a job that starts before the baseline is read would be in it.
        before = running_leases()
        proc = subprocess.Popen(
            [sys.executable, str(HWGATE)] + list(args),
            env=environ(**extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        started.append(proc)
        wait_until_running(before, deadline=20.0)
        return proc

    def running_leases():
        """The leases that name a started job, so their reservation is final."""
        names = set()
        for lease in leases.glob("*.json") if leases.exists() else ():
            try:
                # The full record, written once the job's start time and deadline are known.
                if "thermal_at_start" in json.loads(lease.read_text()):
                    names.add(lease.name)
            except (OSError, ValueError):
                pass
        return names

    def wait_until_running(before, deadline):
        until = time.time() + deadline
        while time.time() < until:
            if running_leases() - before:
                return
            time.sleep(0.05)
        raise AssertionError("the background job just started never took a reservation")

    leases = tmp_path / "state" / "leases"
    run.environ = environ
    run.background = background
    run.leases = leases
    yield run
    for proc in started:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_an_undeclared_cpu_job_is_charged_its_share_of_the_pool(gate):
    """Status counts a third of the cores for it (FAIR_SHARE_JOBS): not all of them, and not none."""
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    assert "budget: 2/8 cores declared" in gate("status").stdout


def test_a_budget_smaller_than_the_seats_still_charges_a_core(gate):
    gate.background("run", "--needs", "cpu", "--", "sleep", "20", HWGATE_CPU_BUDGET=2)
    assert "budget: 1/2 cores declared" in gate("status", HWGATE_CPU_BUDGET=2).stdout


def test_the_core_budget_defaults_to_the_performance_cores(gate):
    """Every other test sets the budget, so this is the only one that reads the machine."""
    p_cores = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                             capture_output=True, text=True).stdout.strip()
    status = gate("status", HWGATE_CPU_BUDGET=None).stdout
    assert "budget: 0/{} cores declared".format(p_cores) in status, status


def test_declared_cpu_jobs_share_the_slot(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "4", "--", "sleep", "20")
    result = gate("run", "--needs", "cpu", "--cpus", "4", "--max-wait", "3", "--", "echo", "ran")
    assert result.returncode == 0
    assert "ran" in result.stdout


def test_undeclared_jobs_share_a_slot(gate):
    """Work that does not ask for speed runs alongside other work."""
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    assert "cpu: 2 of 6 jobs" in gate("status").stdout
    assert "budget: 4/8 cores declared" in gate("status").stdout


def test_a_slot_holds_no_more_than_six_jobs(gate):
    """Sharing is not unlimited: past six, waiting beats thrashing."""
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    result = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
    assert result.returncode == 75
    assert "gpu slot is full: 6 of 6 jobs" in result.stderr
    assert "gpu: 6 of 6 jobs" in gate("status").stdout


def test_status_leaves_an_abandoned_job_running(gate):
    """Reporting is read-only: a command that kills things on a look is a trap."""
    proc = gate.background("run", "--needs", "cpu", "--cpus", "8", "--timeout", "1", "--", "sleep", "20")
    lease = json.loads(next(gate.leases.iterdir()).read_text())
    os.kill(proc.pid, signal.SIGKILL)  # the wrapper, so nothing enforces the timeout
    proc.wait()  # and reap it, so the pid is really gone rather than a zombie
    time.sleep(1.5)
    try:
        gate("status")
        os.killpg(lease["pgid"], 0)
        # Admission is where an abandoned job past its deadline is reaped.
        assert gate("run", "--needs", "cpu", "--cpus", "8", "--max-wait", "5", "--", "true").returncode == 0
        with pytest.raises(ProcessLookupError):
            os.killpg(lease["pgid"], 0)
    finally:
        try:
            os.killpg(lease["pgid"], signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("content", ["[]", '"words"', "17", '{"slots": []}', "{ truncated"])
def test_a_lease_that_is_not_a_readable_record_counts_as_the_whole_machine(gate, content):
    gate("status")
    broken = gate.leases / "4242-broken.json"
    broken.write_text(content)
    holder = hold_lease(broken, 30)
    try:
        status = gate("status")
        assert status.returncode == 0
        assert "budget: 8/8 cores declared" in status.stdout
        # Declared cores never hold a job back.
        assert gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "true").returncode == 0
    finally:
        holder.kill()
        holder.wait()


def test_an_unusable_budget_variable_is_reported_not_raised(gate):
    result = gate("run", "--needs", "gpu", "--", "true", HWGATE_CPU_BUDGET="not a number")
    assert result.returncode == 2
    assert "HWGATE_CPU_BUDGET='not a number' is unusable" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_live_lease_from_another_job_is_counted_and_left_alone(gate):
    gate("status")
    foreign = gate.leases / "4242-abc.json"
    foreign.write_text(json.dumps({"cpus": 2, "started": time.time(), "cmd": "other"}))
    holder = hold_lease(foreign, 30)
    try:
        assert "budget: 2/8 cores declared" in gate("status").stdout
        assert json.loads(foreign.read_text())["cpus"] == 2
        # It names no slots, so it is read as holding both: five more jobs fill the slot.
        for _ in range(SEATS - 1):
            gate.background("run", "--needs", "gpu", "--", "sleep", "20")
        full = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
        assert full.returncode == 75
        assert "gpu slot is full: 6 of 6 jobs" in full.stderr, full.stderr
    finally:
        holder.kill()
        holder.wait()


def test_gpu_jobs_share_the_gpu(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    result = gate("run", "--needs", "gpu", "--max-wait", "3", "--", "echo", "ran")
    assert result.returncode == 0
    assert "ran" in result.stdout


def test_only_a_stable_job_keeps_a_slot_to_itself(gate):
    """--stable is now the only way to be alone on the machine."""
    gate.background("run", "--needs", "gpu", "--stable", "--", "sleep", "20", HWGATE_COOLDOWN=0)
    result = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
    assert result.returncode == 75
    assert "gpu slot busy (held by pid" in result.stderr


def test_a_wait_is_announced_once_while_only_its_counters_change(gate):
    """The holder's running time ticks every poll; that alone is not news."""
    gate.background("run", "--needs", "gpu", "--stable", "--", "sleep", "60", HWGATE_COOLDOWN=0)
    result = gate("run", "--needs", "gpu", "--max-wait", "5", "--", "true")
    assert result.returncode == 75
    assert result.stderr.count("waiting: gpu slot busy (held by pid") == 1, result.stderr
    assert "still waiting" not in result.stderr


def test_a_long_wait_is_repeated_once_a_minute(monkeypatch):
    module = load_hwgate()
    clock = [1000.0]
    monkeypatch.setattr(module, "time", types.SimpleNamespace(
        time=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(module, "read_thermal", lambda: (0, 0.0, 0.0))
    monkeypatch.setattr(module, "too_hot_to_start",
                        lambda *a: "cooling down for {:.0f}s".format(1300 - clock[0]))
    logged = []
    monkeypatch.setattr(module, "log", logged.append)
    assert module.acquire(["gpu"], 0, set(), 200, False)[0] is None
    assert sum(m.startswith("waiting: ") for m in logged) == 1, logged
    assert sum(m.startswith("still waiting after ") for m in logged) == 3, logged


def test_declared_cpus_reach_the_job_as_thread_limits(gate):
    result = gate("run", "--needs", "cpu", "--cpus", "3", "--", "sh", "-c",
                  "echo $HWGATE_CPUS $OMP_NUM_THREADS $RAYON_NUM_THREADS")
    assert result.stdout.split() == ["3", "3", "3"]


def test_a_thread_limit_the_caller_chose_is_left_alone(gate):
    result = gate("run", "--needs", "cpu", "--cpus", "3", "--", "sh", "-c", "echo $OMP_NUM_THREADS",
                  OMP_NUM_THREADS=1)
    assert result.stdout.strip() == "1"


def test_fair_heat_still_lets_jobs_share_a_slot(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--", "sleep", "20")
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "echo", "ran",
                  HWGATE_FORCE_THERMAL=1)
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    # Nor does it widen a job to slots it never asked for.
    other = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "echo", "ran", HWGATE_FORCE_THERMAL=1)
    assert other.returncode == 0 and "ran" in other.stdout, other.stderr


def test_a_stable_job_takes_only_its_slots_alone(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    beside = gate("run", "--needs", "cpu", "--stable", "--max-wait", "2", "--", "echo", "ran", HWGATE_COOLDOWN=0)
    assert beside.returncode == 0 and "ran" in beside.stdout, beside.stderr
    alone = gate("run", "--needs", "gpu", "--stable", "--max-wait", "0.2", "--", "true", HWGATE_COOLDOWN=0)
    assert alone.returncode == 75
    assert "gpu slot busy" in alone.stderr and "--stable takes its slots alone" in alone.stderr, alone.stderr


def test_a_gpu_benchmark_runs_beside_cpu_work_but_one_stable_job_at_a_time(gate):
    bench = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "20",
                            HWGATE_COOLDOWN=0)
    wait_for_status(gate, "gpu: busy")
    tests = gate("run", "--needs", "cpu", "--cpus", "2", "--max-wait", "1", "--", "echo", "ran")
    assert tests.returncode == 0 and "ran" in tests.stdout, tests.stderr
    second = gate("run", "--needs", "cpu", "--stable", "--max-wait", "0.5", "--", "true", HWGATE_COOLDOWN=0)
    assert second.returncode == 75, second.stderr
    assert "another --stable job is running: pid" in second.stderr, second.stderr
    bench.terminate()
    bench.wait(timeout=20)


@pytest.mark.parametrize("stable", [True, False], ids=["stable-job", "plain-job"])
def test_a_stable_override_clears_only_the_running_stable_job_beyond_its_slots(gate, stable):
    other = gate.background("run", "--needs", "gpu", *(["--stable"] if stable else []), "--max-wait", "3", "--",
                            "sleep", "60", HWGATE_COOLDOWN=0)
    wait_for_status(gate, "gpu: busy" if stable else "gpu: 1 of")
    result = gate("run", "--needs", "cpu", "--stable", "--max-wait", "20", "--user-override", "bench the cpu now",
                  "--", "echo", "ran", HWGATE_COOLDOWN=0)
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert ("and the running --stable job" in result.stderr), result.stderr
    if stable:
        assert other.wait(timeout=20) == 78
    else:
        assert other.poll() is None, "an ordinary job on another slot was killed"
        other.terminate()
        other.wait(timeout=20)


def test_a_nested_job_is_not_held_back_by_a_barrier(gate):
    """Whoever raised it may be waiting on this job's parent, which cannot end.

    The waiter here is held up by an unrelated sharer, which is enough to show
    the exemption; the cycle it protects against needs the waiter to be behind
    the parent itself.
    """
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu,cpu", "--stable",
         "--max-wait", "25", "--", "true"],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    parent = None
    try:
        wait_for_barrier(gate, "gpu")
        parent = subprocess.Popen(
            [sys.executable, str(HWGATE), "run", "--needs", "cpu", "--cpus", "4", "--",
             sys.executable, str(HWGATE), "run", "--needs", "gpu", "--max-wait", "8",
             "--", "echo", "nested ran"],
            env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
        out, _ = parent.communicate(timeout=40)
        assert parent.returncode == 0
        assert "nested ran" in out
    finally:
        for proc in (waiter, parent):
            if proc is not None:
                proc.kill()
                proc.wait()


def test_a_stable_job_on_a_full_budget_waits_on_the_lock_and_raises_its_barrier(gate):
    """Refused by the budget instead, it would raise no barrier, and sharers declaring
    cores could keep it out for as long as they kept arriving."""
    for _ in range(2):
        gate.background("run", "--needs", "cpu", "--cpus", "4", "--", "sleep", "20")
    waiter = gate("run", "--needs", "cpu", "--stable", "--max-wait", "0.2", "--", "true",
                  HWGATE_COOLDOWN=0)
    assert waiter.returncode == 75
    assert "waiting for the whole cpu slot" in waiter.stderr, waiter.stderr
    assert "cpu budget" not in waiter.stderr


def test_a_job_waiting_for_the_whole_gpu_slot_holds_sharers_back_too(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable",
         "--max-wait", "25", "--", "true"],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    try:
        wait_for_barrier(gate, "gpu")
        refused = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
        assert refused.returncode == 75
        assert "pid {} has waited longer and goes first".format(waiter.pid) in refused.stderr, refused.stderr
    finally:
        waiter.kill()
        waiter.wait()


def test_no_barrier_is_raised_when_no_sharer_is_in_the_way(gate):
    """Two jobs that both want the machine alone owe each other nothing."""
    gate.background("run", "--needs", "cpu", "--stable", "--", "sleep", "20", HWGATE_COOLDOWN=0)
    result = gate("run", "--needs", "cpu", "--stable", "--max-wait", "0.2", "--", "true",
                  HWGATE_COOLDOWN=0)
    assert result.returncode == 75
    assert "waiting for the whole" not in result.stderr
    # Raising one creates the file, so its absence is the durable proof. Both slots are
    # checked: this job asks for both, and it is refused on whichever is tried first.
    for slot in ("cpu", "gpu"):
        assert not (gate.leases.parent / (slot + ".barrier")).exists(), slot


def test_a_job_waiting_for_a_whole_slot_is_not_starved_by_sharers(gate):
    holder = gate.background("run", "--needs", "cpu", "--cpus", "4", "--", "sleep", "20")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "cpu", "--stable",
         "--max-wait", "20", "--", "true"],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    try:
        wait_for_barrier(gate, "cpu")
        # The stream of sharers that would otherwise keep the slot busy forever.
        refused = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "true")
        assert refused.returncode == 75
        assert "goes first" in refused.stderr
    finally:
        holder.terminate()
        holder.wait()
        assert waiter.wait(timeout=30) == 0
        waiter.stdout.close()
        waiter.stderr.close()


def test_a_killed_job_gives_its_budget_back(gate):
    proc = gate.background("run", "--needs", "cpu", "--cpus", "8", "--", "sleep", "20")
    lease = json.loads(next(gate.leases.iterdir()).read_text())
    os.kill(proc.pid, signal.SIGKILL)
    os.killpg(lease["pgid"], signal.SIGKILL)
    result = gate("run", "--needs", "cpu", "--cpus", "8", "--max-wait", "5", "--", "echo", "ran")
    assert result.returncode == 0
    assert list(gate.leases.iterdir()) == []


def test_a_nested_job_reuses_the_slots_it_already_holds(gate):
    """It runs straight through, so it never takes a reservation of its own."""
    result = gate("run", "--needs", "cpu", "--cpus", "4", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--cpus", "4", "--max-wait", "3", "--", "sh", "-c",
                  "ls $HWGATE_STATE_DIR/leases | wc -l", HWGATE_CPU_BUDGET=4)
    assert result.returncode == 0
    assert result.stdout.strip() == "1"


def test_a_nested_job_does_not_inflate_what_the_machine_reports(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "4", "--", sys.executable, str(HWGATE),
                    "run", "--needs", "gpu,cpu", "--cpus", "4", "--", "sleep", "20")
    # background() returns on the parent's lease; the nested job takes the gpu slot after.
    until = time.time() + 10
    while "gpu: 1 of 6 jobs" not in gate("status").stdout:
        assert time.time() < until, "the nested job never took its gpu seat"
        time.sleep(0.05)
    assert "budget: 4/8 cores declared" in gate("status").stdout


def test_a_declared_core_count_claims_the_cpu_slot_too(gate):
    """A job from an older hwgate holds the slot and has no lease to be counted."""
    gate("status")
    lock = open(gate.leases.parent / "cpu.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = gate("run", "--needs", "gpu", "--cpus", "1", "--max-wait", "0.2", "--", "true")
        assert result.returncode == 75
        assert "cpu slot busy" in result.stderr
    finally:
        lock.close()


def test_status_reports_the_budget_and_the_sharers(gate):
    assert "budget: 0/8 cores declared" in gate("status").stdout
    job = gate.background("run", "--needs", "gpu,cpu", "--cpus", "5", "--", "sleep", "20")
    status = gate("status").stdout
    assert "budget: 5/8 cores declared" in status
    pid = [json.loads(p.read_text()) for p in gate.leases.glob("*.json")][0]["child_pid"]
    for slot in ("gpu", "cpu"):
        assert "{}: 1 of 6 jobs (job {})".format(slot, pid) in status, status
    # One entry for the job, however many slots it shares.
    assert status.count("job {}: shares gpu+cpu, 5 cores".format(pid)) == 1, status
    assert "    sleep 20\n" in status


def test_status_lists_a_job_once_and_fits_its_command_to_a_line(gate):
    args = ["--arg{}={}".format(i, "x" * 20) for i in range(12)]
    gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--",
                    sys.executable, "-c", "import time; time.sleep(30)", *args)
    status = gate("status").stdout
    pid = [json.loads(p.read_text()) for p in gate.leases.glob("*.json")][0]["child_pid"]
    assert "gpu: busy (job {})".format(pid) in status and "cpu: free" in status, status
    assert status.count("job {}: --stable, holds gpu".format(pid)) == 1, status
    command = next(line for line in status.splitlines() if "time.sleep(30)" in line)
    cut = re.search(r"^ +(.*) … \(\+(\d+) words\)$", command)
    assert len(command) <= 160 and cut, command
    full = next(line for line in gate("status", "--full").stdout.splitlines() if "time.sleep(30)" in line)
    assert full.endswith(" ".join(args)), full
    # What is shown plus what is counted is the whole command.
    assert len(cut.group(1).split(" ")) + int(cut.group(2)) == len(full.strip().split(" ")), (command, full)
    assert "\033[" not in status


@pytest.mark.parametrize("case", ["multiline", "long-first-word"])
def test_status_keeps_every_command_on_one_bounded_line(gate, tmp_path, case):
    if case == "multiline":
        command = [sys.executable, "-c", "import time\ntime.sleep(30)"]
    else:
        python = tmp_path / ("p" * 200)
        python.symlink_to(sys.executable)
        command = [str(python), "-c", "import time; time.sleep(30)", "a", "b"]
    gate.background("run", "--needs", "gpu", "--", *command)
    lines = gate("status").stdout.splitlines()
    job = next(i for i, line in enumerate(lines) if line.startswith("job "))
    assert lines[job + 2].startswith("    in "), lines
    assert len(lines[job + 1]) <= 160, lines[job + 1]


def test_status_full_shows_a_command_past_500_characters(gate):
    tail = "--end-" + "y" * 600
    gate.background("run", "--needs", "gpu", "--", sys.executable, "-c", "import time; time.sleep(30)", tail)
    assert tail + "\n" in gate("status", "--full").stdout


def wait_for_status(gate, text, deadline=15.0):
    until = time.time() + deadline
    while time.time() < until:
        status = gate("status").stdout
        if text in status:
            return status
        time.sleep(0.1)
    raise AssertionError("status never showed {!r}:\n{}".format(text, status))


def test_status_lists_waiting_jobs_by_arrival_and_tags_whole_slot_takers(gate):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "30")

    def wait_in_line(*args):
        return subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "gpu", *args],
                                env=gate.environ(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    older = wait_in_line("--max-wait", "30", "--", "echo", "older")
    wait_for_status(gate, "queue: 1 waiting")
    whole = wait_in_line("--stable", "--max-wait", "30", "--", "echo", "whole")
    status = wait_for_status(gate, "queue: 2 waiting, in queue order")
    until = time.time() + 10
    while "starting" in status and time.time() < until:  # listed, but not refused yet
        status = gate("status").stdout
    try:
        lines = status.splitlines()
        first = next(i for i, line in enumerate(lines) if line.startswith("  #1 pid {}:".format(older.pid)))
        second = next(i for i, line in enumerate(lines) if line.startswith("  #2 pid {}:".format(whole.pid)))
        assert first < second, status
        assert "needs gpu, waiting" in lines[first] and "whole slot" not in lines[first], status
        # Only the first one's reason is shown, above the list.
        assert lines[first - 1].startswith("  #1 waits: ") and "slot is full" in lines[first - 1], status
        assert lines[first + 1].strip() == "echo older", status
        assert "--stable, needs gpu," in lines[second], status
        # It gives way to the older waiter, so it holds no barrier against it.
        assert "whole slot" not in lines[second], status
        assert lines[second + 1].strip() == "echo whole" and "goes first" not in status, status
    finally:
        for proc in (older, whole):
            proc.kill()
            proc.wait()
    # A waiter that is gone leaves the queue, however it went.
    assert "queue:" not in gate("status").stdout


def test_status_shows_every_slot_of_a_holder_known_only_from_its_info_files(gate, tmp_path):
    """A version without leases left only info files; its job is still listed once, with both slots."""
    state = tmp_path / "state"
    gate("status")
    info = {"wrapper_pid": os.getpid(), "child_pid": 4242, "pgid": 4242, "cmd": "old bench", "cwd": "/",
            "slots": ["gpu", "cpu"], "stable": True, "started": time.time()}
    for slot in ("gpu", "cpu"):
        (state / (slot + ".json")).write_text(json.dumps(info))
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl,sys,time\n"
                               "fs=[open(p,'a') for p in sys.argv[1:]]\n"
                               "[fcntl.flock(f, fcntl.LOCK_EX) for f in fs]\nprint(flush=True)\ntime.sleep(30)",
                               str(state / "gpu.lock"), str(state / "cpu.lock")], stdout=subprocess.PIPE, text=True)
    try:
        holder.stdout.readline()
        status = gate("status").stdout
        assert "gpu: busy (job 4242)" in status and "cpu: busy (job 4242)" in status, status
        assert status.count("job 4242: --stable, holds gpu+cpu") == 1, status
    finally:
        holder.kill()
        holder.wait()


def test_a_queue_entry_that_cannot_be_written_leaves_nothing_behind(monkeypatch, tmp_path):
    module = load_hwgate()
    monkeypatch.setattr(module, "STATE_DIR", str(tmp_path))
    (tmp_path / "queue").mkdir()
    before = len(os.listdir("/dev/fd"))

    def full(fd, text):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(module, "write_text", full)
    with pytest.raises(OSError):
        module.queue_entry({"pid": os.getpid()})
    assert os.listdir(tmp_path / "queue") == []
    assert len(os.listdir("/dev/fd")) == before


def test_status_shows_a_stable_waiter_held_back_by_heat_needs_only_its_slots_and_holds_no_barrier(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--", "sleep", "30")
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "30",
                               "--", "true"], env=gate.environ(HWGATE_FORCE_THERMAL=1),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        lines = wait_for_status(gate, "queue: 1 waiting").splitlines()
        line = next(line for line in lines if line.startswith("  #1 pid {}:".format(waiter.pid)))
        assert "needs gpu," in line and "gpu+cpu" not in line and "hold back" not in line, lines
    finally:
        waiter.kill()
        waiter.wait()


def test_a_job_leaves_the_queue_once_admitted(gate):
    gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "6")
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "gpu", "--max-wait", "20", "--",
                               "sleep", "30"], env=gate.environ(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_status(gate, "queue: 1 waiting")
        status = wait_for_status(gate, "\n    sleep 30\n")  # the holder finished and the waiter took the slot
        assert "queue:" not in status, status
    finally:
        waiter.kill()
        waiter.wait()


def test_status_says_so_when_it_cannot_read_the_budget(gate):
    gate("status")
    lock = open(gate.leases.parent / "admit.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "budget: unknown" in gate("status").stdout
    finally:
        lock.close()


def test_a_job_inside_a_gated_job_is_recognised_without_its_environment(gate, tmp_path):
    """A scrubbed environment must not turn a nested job into a deadlock.

    The parent has to be admitted before the barrier goes up, or it would wait
    out the sharer and the nested job would never meet a barrier at all.
    """
    go = tmp_path / "go"
    parent = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "cpu", "--cpus", "4", "--", "sh", "-c",
         # Bounded: a mutant that loses this shell must not leave it forking `sleep` forever.
         "i=0; while [ ! -f {0} ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done; "
         "[ -f {0} ] || exit 1; exec "
         "env -u HWGATE_HELD -u HWGATE_HELD_CPUS "
         "{1} {2} run --needs cpu "
         "--cpus 1 --max-wait 8 -- echo inner ran".format(go, sys.executable, HWGATE)],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    waiter = None
    try:
        for _ in range(200):
            if any("pgid" in p.read_text() for p in gate.leases.glob("*.json") if p.is_file()):
                break
            time.sleep(0.05)
        waiter = subprocess.Popen(
            [sys.executable, str(HWGATE), "run", "--needs", "cpu", "--stable",
             "--max-wait", "40", "--", "true"],
            env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
        wait_for_barrier(gate, "cpu")
        go.write_text("")
        out, err = parent.communicate(timeout=40)
        assert parent.returncode == 0, err
        assert "inner ran" in out
    finally:
        for proc in (parent, waiter):
            if proc is not None:
                proc.kill()
                proc.wait()


def test_a_barrier_names_who_is_waiting(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "4", "--", "sleep", "20")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "cpu", "--stable",
         "--max-wait", "25", "--", "true"],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    try:
        wait_for_barrier(gate, "cpu")
        refused = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "true")
        assert refused.returncode == 75
        assert "pid {} has waited longer and goes first".format(waiter.pid) in refused.stderr, refused.stderr
        assert "pid {} ".format(waiter.pid) in gate("status").stdout
    finally:
        waiter.kill()
        waiter.wait()


def test_a_core_budget_of_zero_is_refused_rather_than_read_as_one(gate):
    result = gate("run", "--needs", "cpu", "--", "true", HWGATE_CPU_BUDGET=0)
    assert result.returncode == 2
    assert "HWGATE_CPU_BUDGET=" in result.stderr and "at least 1" in result.stderr


@pytest.mark.parametrize("parent", [
    pytest.param(["run", "--needs", "gpu"], id="parent-shares-the-slot"),
    pytest.param(["run", "--needs", "gpu", "--stable"], id="parent-holds-every-slot-whole"),
])
def test_stable_refuses_to_run_inside_any_gated_job(gate, parent):
    """Nesting skips acquisition, and acquisition is where --stable gets its guarantees.

    A parent holding the slot whole is no better than one sharing it: the nested job
    still never takes the other slot, never waits for nominal heat, and is never
    watched for throttling, so it would report numbers it did not earn.
    """
    result = gate(*parent, "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--stable", "--max-wait", "2", "--", "echo", "measured",
                  HWGATE_COOLDOWN=0)
    assert result.returncode == 2
    assert "--stable cannot run inside another gated job" in result.stderr
    assert "measured" not in result.stdout


def overrides(tmp_path):
    path = tmp_path / "state" / "overrides.log"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("by_wrapper", [False, True], ids=["job-pid", "wrapper-pid"])
def test_kill_ends_a_job_and_the_job_reports_the_reason(gate, tmp_path, by_wrapper):
    holder = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "60")
    status = wait_for_status(gate, "sleep 60")
    pid = holder.pid if by_wrapper else int(re.search(r"\(job (\d+)\)", status).group(1))
    result = gate("kill", str(pid), "--reason", "oom")
    assert result.returncode == 0, result.stderr
    _, err = holder.communicate(timeout=20)
    assert holder.returncode == 80, err
    assert "reason: 'oom'" in err and "fix that cause" in err, err
    assert "stable run:" not in err, err
    assert [(e["event"], e["reason"]) for e in overrides(tmp_path)] == [("killed", "oom")]


@pytest.mark.parametrize("args, code", [(["1", "--reason", "timeout"], 1), (["1", "--reason", " "], 2)],
                         ids=["no-such-job", "blank-reason"])
def test_kill_refuses_without_a_running_job_or_a_reason(gate, args, code):
    result = gate("kill", *args)
    assert result.returncode == code, result.stderr


def test_an_override_instruction_shaped_like_a_kill_is_still_an_override(gate):
    holder = gate.background("run", "--needs", "gpu", "--max-wait", "3", "--", "sleep", "60")
    instruction = '{"by": "kill", "reason": "oom"}'
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", instruction, "--", "true")
    assert result.returncode == 0, result.stderr
    _, err = holder.communicate(timeout=20)
    assert holder.returncode == 78 and "--user-override" in err, err


def test_a_job_exiting_80_itself_keeps_its_stable_report(gate):
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c", "exit 80")
    assert result.returncode == 80
    assert "stable run:" in result.stderr and "KILLED" not in result.stderr, result.stderr


def test_kill_of_a_pid_two_jobs_name_ends_only_the_job_status_shows(gate, tmp_path):
    holder = gate.background("run", "--needs", "cpu", "--cpus", "2", "--", sys.executable, str(HWGATE),
                             "run", "--needs", "gpu", "--", "sleep", "20")
    wait_for_status(gate, "gpu: 1 of")  # the inner job holds its own slot, so its wrapper is the outer job's pid
    outer = int(re.search(r"cpu: .*\(job (\d+)\)", gate("status").stdout).group(1))
    result = gate("kill", str(outer), "--reason", "timeout")
    assert result.returncode == 0, result.stderr
    assert holder.wait(timeout=20) == 80
    assert [e["event"] for e in overrides(tmp_path)] == ["killed"]


def test_a_user_override_kills_the_holder_runs_at_once_and_is_recorded(gate, tmp_path):
    holder = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "60")
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "run my eval now", "--",
                  "echo", "ran")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    _, err = holder.communicate(timeout=20)
    assert holder.returncode == 78 and "run my eval now" in err, err
    assert "stable run:" not in err
    events = overrides(tmp_path)
    assert [e["event"] for e in events] == ["override", "killed"]
    assert all(e["instruction"] == "run my eval now" for e in events)
    assert "sleep 60" in events[1]["victim"]


# Fair heat must not widen the takeover to the cpu slot, whose holder it was never asked to kill.
@pytest.mark.parametrize("thermal", [0, 1], ids=["nominal", "fair"])
def test_a_user_override_leaves_jobs_on_other_slots_running(gate, thermal):
    holder = gate.background("run", "--needs", "cpu", "--", "sleep", "60")
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "use the gpu", "--", "echo", "ran",
                  HWGATE_FORCE_THERMAL=thermal)
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert holder.poll() is None


def test_a_user_override_starts_past_heat_and_battery(gate):
    holder = gate.background("run", "--needs", "gpu", "--", "sleep", "60")
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "now", "--", "echo", "ran",
                  HWGATE_FORCE_THERMAL=2, HWGATE_FORCE_BATTERY="34,0")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert holder.wait(timeout=20) == 78


def test_a_user_override_keeps_its_slot_to_itself(gate):
    gate.background("run", "--needs", "gpu", "--user-override", "mine", "--", "sleep", "60")
    assert gate("run", "--needs", "gpu", "--max-wait", "1", "--", "true").returncode == 75


def job_pid(gate):
    """The pid of the one job holding a lease."""
    (lease,) = [json.loads(p.read_text()) for p in gate.leases.glob("*.json")]
    return lease["child_pid"]


def wait_for_exit(pid, deadline=10.0):
    until = time.time() + deadline
    while time.time() < until:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError("pid {} never exited".format(pid))


def test_a_victim_still_cleaning_up_is_killed_and_recorded_once(gate, tmp_path):
    # Its fans take 4s to hand back, so the override retries while its lease is still live.
    helper, _ = fake_fan_helper(tmp_path, block=("auto",), block_seconds=4)
    holder = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "60",
                             HWGATE_FAN_CMD=helper)
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "now", "--", "echo", "ran")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert result.stderr.count("--user-override: killing") == 1, result.stderr
    assert [e["event"] for e in overrides(tmp_path)] == ["override", "killed"]
    assert holder.wait(timeout=20) == 78


def test_a_victim_whose_wrapper_is_stopped_is_killed_once(gate, tmp_path):
    """A stopped wrapper never reaps its killed job, which then still looks alive to every retry."""
    holder = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "60")
    holder.send_signal(signal.SIGSTOP)
    try:
        # Past the first attempt's 10s grace for the unreaped job, so later attempts see it too.
        result = gate("run", "--needs", "gpu", "--max-wait", "14", "--user-override", "now", "--", "true")
        assert result.returncode == 75, result.stderr
        assert result.stderr.count("--user-override: killing") == 1, result.stderr
        assert [e["event"] for e in overrides(tmp_path)] == ["override", "killed"]
    finally:
        holder.send_signal(signal.SIGCONT)
    assert holder.wait(timeout=20) == 78


def test_a_user_override_clears_a_job_stranded_by_a_killed_wrapper(gate, tmp_path):
    wrapper = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c",
                              "sleep 45 & sleep 1")
    pid = job_pid(gate)
    wrapper.kill()
    wrapper.wait()
    wait_for_exit(pid)  # its main process has exited; the background sleep still holds the slot
    assert gate("run", "--needs", "gpu", "--max-wait", "1", "--", "true").returncode == 75
    other = gate("run", "--needs", "cpu", "--stable", "--max-wait", "1", "--", "true", HWGATE_COOLDOWN=0)
    assert other.returncode == 75 and "one runs at a time" in other.stderr, other.stderr
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "now", "--", "echo", "ran")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert [e["event"] for e in overrides(tmp_path)] == ["override", "killed"]


def test_a_user_override_never_kills_a_process_that_reused_a_holders_pid(gate, tmp_path):
    bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
    gate.leases.mkdir(parents=True, exist_ok=True)
    lease = gate.leases / "planted.json"
    # A live lease whose job's pid now belongs to an unrelated process: the start times differ.
    lease.write_text(json.dumps({"cpus": 0, "slots": ["gpu"], "shared": [], "wrapper_pid": bystander.pid,
                                 "child_pid": bystander.pid, "pgid": bystander.pid,
                                 "child_start": "Thu Jan  1 00:00:00 1970", "cmd": "the original job"}))
    holder = hold_lease(lease)
    try:
        result = gate("run", "--needs", "gpu", "--user-override", "now", "--", "true")
        assert result.returncode == 0, result.stderr
        assert bystander.poll() is None
        assert [e["event"] for e in overrides(tmp_path)] == ["override"]
    finally:
        bystander.kill()
        holder.kill()


def test_a_job_that_already_finished_is_not_reported_killed(gate, tmp_path):
    helper, _ = fake_fan_helper(tmp_path, block=("auto",), block_seconds=4)
    holder = gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "true",
                             HWGATE_FAN_CMD=helper)
    wait_for_exit(job_pid(gate))  # its wrapper is still handing the fans back
    result = gate("run", "--needs", "gpu", "--max-wait", "20", "--user-override", "now", "--", "echo", "ran")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    assert holder.wait(timeout=20) == 0
    assert [e["event"] for e in overrides(tmp_path)] == ["override"]


@pytest.mark.parametrize("instruction", ["", "   "])
def test_a_user_override_needs_the_instruction(gate, instruction):
    result = gate("run", "--needs", "gpu", "--user-override", instruction, "--", "echo", "ran")
    assert result.returncode == 2 and "quoted verbatim" in result.stderr, result.stderr
    assert "ran" not in result.stdout


def test_a_user_override_refuses_to_kill_the_job_it_runs_in(gate):
    result = gate("run", "--needs", "cpu", "--max-wait", "3", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "gpu", "--user-override", "now", "--", "echo", "ran")
    assert result.returncode == 2 and "cannot run inside another gated job" in result.stderr
    assert "ran" not in result.stdout


def test_stable_runs_normally_when_nothing_encloses_it(gate):
    """The refusal must not reach a --stable job that is nobody's child."""
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "echo", "measured",
                  HWGATE_COOLDOWN=0)
    assert result.returncode == 0
    assert "measured" in result.stdout
    assert "stable run:" in result.stderr


def test_stable_waits_longer_after_heat_than_other_jobs_do(gate, tmp_path):
    """70s after both kinds of reading: past the 60s heat cooldown, inside the 120s --stable one."""
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    ago = time.time() - 70
    (state / "last_warm").write_text(str(ago))
    (state / "last_hot").write_text(str(ago))
    before = time.time()
    out = gate("status").stdout
    after = time.time()
    assert "cooling down" not in out
    left = re.search(r"--stable admits in (\d+)s", out)
    assert left and ago + 120 - after - 1 <= int(left.group(1)) <= ago + 120 - before + 1, out
    assert gate("run", "--needs", "gpu", "--max-wait", "2", "--", "echo", "plain").returncode == 0
    stable = gate("run", "--needs", "gpu", "--stable", "--max-wait", "2", "--", "echo", "measured")
    assert stable.returncode == 75 and "before a --stable run" in stable.stderr
    assert "measured" not in stable.stdout


def test_a_low_battery_that_is_not_charging_refuses_at_once(gate):
    # No --max-wait: a refusal must not turn into a wait.
    result = gate("run", "--needs", "gpu", "--", "echo", "ran", HWGATE_FORCE_BATTERY="34,0")
    assert result.returncode == 77 and "until the Mac is on power" in result.stderr, result.stderr
    assert "ran" not in result.stdout


def test_on_power_with_the_battery_not_charging_nothing_waits(gate):
    """A charge limit or paused charging: the adapter carries the load, so the level does not fall."""
    run = lambda reading: gate("run", "--needs", "cpu", "--max-wait", "1", "--", "echo", "ran",
                               HWGATE_FORCE_BATTERY=reading)
    result = run("20,power")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr
    # Not even a recovery a charging reading started.
    assert run("34,1").returncode == 75
    assert run("40,power").returncode == 0


@pytest.mark.parametrize("level, code", [("34", 75), ("40", 75), ("49", 75), ("50", 0)])
def test_a_charging_battery_holds_jobs_until_50_percent_once_it_fell_below_35(gate, level, code):
    assert gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true", HWGATE_FORCE_BATTERY="34,1").returncode == 75
    result = gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true", HWGATE_FORCE_BATTERY=level + ",1")
    assert result.returncode == code, result.stderr
    assert ("charging; jobs wait for 50%" in result.stderr) is (code == 75)


def test_a_battery_that_never_fell_below_35_holds_nothing_back(gate):
    for reading in ("36,1", "36,0", "100,0"):
        assert gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true", HWGATE_FORCE_BATTERY=reading).returncode == 0


def test_battery_recovery_ends_at_50_percent_and_unplugging_above_35_admits(gate):
    run = lambda reading: gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true",
                               HWGATE_FORCE_BATTERY=reading).returncode
    assert run("34,1") == 75
    assert run("40,0") == 0
    assert run("50,1") == 0
    assert run("40,1") == 0


@pytest.mark.parametrize("later, code", [("34,0", 77), ("50,1", 0)])
def test_a_job_waiting_for_the_battery_follows_the_next_reading(gate, tmp_path, later, code):
    reading = tmp_path / "battery"
    reading.write_text("34,1")
    proc = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--", "true"],
                            env=gate.environ(HWGATE_FORCE_BATTERY=reading), stderr=subprocess.PIPE, text=True)
    first = proc.stderr.readline()
    assert "waiting: battery at 34% and charging" in first, first
    # Replaced whole, so the waiter never reads a half-written file.
    (tmp_path / "next").write_text(later)
    os.replace(tmp_path / "next", reading)
    _, err = proc.communicate(timeout=20)
    assert proc.returncode == code, first + err


def test_status_reports_the_battery(gate):
    assert "battery: 80%, on battery" in gate("status", HWGATE_FORCE_BATTERY="80,0").stdout
    assert "battery: 80%, on power, not charging" in gate("status", HWGATE_FORCE_BATTERY="80,power").stdout
    assert "battery" not in gate("status").stdout
    # Reporting a low reading must not start a recovery a job would then wait out.
    assert "jobs wait for 50%" in gate("status", HWGATE_FORCE_BATTERY="34,1").stdout
    assert gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true", HWGATE_FORCE_BATTERY="40,1").returncode == 0


@pytest.mark.parametrize("reply, reading", [
    (plistlib.dumps([{"CurrentCapacity": 39, "MaxCapacity": 100, "IsCharging": True,
                      "ExternalConnected": True}]), (39.0, "charging")),
    (plistlib.dumps([{"CurrentCapacity": 4000, "MaxCapacity": 5000, "IsCharging": False}]), (80.0, "battery")),
    (plistlib.dumps([{"CurrentCapacity": 80, "MaxCapacity": 100, "IsCharging": False, "ExternalConnected": True,
                      "Amperage": -17}]), (80.0, "power")),
    (plistlib.dumps([{"CurrentCapacity": 30, "MaxCapacity": 100, "IsCharging": False, "ExternalConnected": True,
                      "Amperage": -900}]), (30.0, "battery")),
    (plistlib.dumps([{"CurrentCapacity": 30, "MaxCapacity": 100, "IsCharging": False, "ExternalConnected": True,
                      "Amperage": (1 << 64) - 900}]), (30.0, "battery")),
    (plistlib.dumps([{"CurrentCapacity": 30, "MaxCapacity": 100, "IsCharging": False, "ExternalConnected": False,
                      "Amperage": 0}]), (30.0, "battery")),
    (b"", None),
], ids=["charging", "mAh-on-battery", "on-power-holding-near-zero", "plugged-in-draining", "draining-unsigned",
        "unplugged-idle", "no-battery"])
def test_the_battery_is_read_from_ioreg(monkeypatch, reply, reading):
    module = load_hwgate()
    monkeypatch.delenv("HWGATE_FORCE_BATTERY", raising=False)
    monkeypatch.setattr(module.subprocess, "run",
                        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=reply))
    assert module.battery() == reading


def test_frequencies_are_reported_against_the_hardware_maximum(gate):
    tables = load_hwgate().dvfs_tables()
    if not all(tables.values()):
        pytest.skip("no DVFS table on this machine")
    status = gate("status").stdout
    for slot, table in tables.items():
        assert "{} {:.0f} MHz".format(slot, max(table)) in status
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "echo", "measured")
    assert "hardware max {:.0f} MHz".format(max(tables["gpu"])) in result.stderr


def forced_gpu_share(tmp_path, share):
    """A frequency file pinning a fully busy GPU at `share` of this machine's real hardware max."""
    table = load_hwgate().dvfs_tables().get("gpu")
    if not table:
        pytest.skip("no DVFS table on this machine")
    path = tmp_path / "freq.json"
    path.write_text(json.dumps({"gpu": [max(table) * share, 1.0]}))
    return path


# A hinted or aborted run needs samples, so it gets time to spare; the others pass however few it takes.
@pytest.mark.parametrize("share, hinted, seconds", [(0.8, True, "6"), (0.9, False, "3")])
def test_a_stable_run_below_85_percent_of_the_hardware_max_is_told_to_rerun(gate, tmp_path, share, hinted, seconds):
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", seconds,
                  HWGATE_FORCE_FREQ=forced_gpu_share(tmp_path, share))
    assert result.returncode == 0
    assert ("cool down and rerun" in result.stderr) is hinted, result.stderr


@pytest.mark.parametrize("share, code, seconds", [(0.8, 76, "60"), (0.9, 0, "4")])
def test_min_freq_ratio_aborts_a_run_that_stays_below_it(gate, tmp_path, share, code, seconds):
    result = gate("run", "--needs", "gpu", "--stable", "--min-freq-ratio", "0.85", "--throttle-budget", "1",
                  "--max-wait", "3", "--", "sleep", seconds, HWGATE_FORCE_FREQ=forced_gpu_share(tmp_path, share))
    assert result.returncode == code, result.stderr
    assert ("below 85% of its" in result.stderr) is (code == 76)


# Forced counters cover 0.5s of OFF time, about as long as a run of a short job takes, since
# counters that do not cover the run leave it unqualified.
PAD = 12_000_000


def residency_run(gate, tmp_path, delta, threshold="0.999", table=(500, 1000), exit_code=0, cltm=None, **extra):
    """A --stable run whose job moves the forced GPU state counters (and CLTM's) by these deltas from a nonzero start."""
    def endpoints(delta, pad):
        before = [[name, 7_000_000 + i] for i, (name, _) in enumerate(delta)]
        return before, [[name, ticks + by + (PAD if name == pad else 0)] for (name, ticks), (_, by) in zip(before, delta)]

    path = tmp_path / "states.json"
    before, after = endpoints(delta, "OFF")
    first, last = {"table": list(table), "states": before}, {"table": list(table), "states": after}
    if cltm is not None:
        first["cltm"], last["cltm"] = endpoints(cltm, None)
    path.write_text(json.dumps(first))
    write = "import sys; open(sys.argv[1], 'w').write(sys.argv[2]); sys.exit(int(sys.argv[3]))"
    extra.setdefault("HWGATE_TOP_CLOCK_MIN_ACTIVE", "0")
    return gate("run", "--needs", "gpu", "--stable", "--min-top-clock-residency", threshold, "--max-wait", "3",
                "--", sys.executable, "-c", write, str(path), json.dumps(last), str(exit_code),
                HWGATE_FORCE_GPU_STATES=path, **extra)


@pytest.mark.parametrize("below, threshold, code", [(1, "0.999", 0), (2, "0.999", 79),
                                                    (1, "0.99900000000000000001", 79)])
def test_top_clock_residency_compares_exactly_at_the_threshold(gate, tmp_path, below, threshold, code):
    result = residency_run(gate, tmp_path, [("OFF", 500), ("P1", below), ("P2", 1000 - below)], threshold)
    assert result.returncode == code, result.stderr
    assert ("CLOCK_RESIDENCY_BELOW_THRESHOLD" in result.stderr) is (code == 79), result.stderr
    # Deltas from a nonzero start, not the counters' totals.
    assert "{:.2%} of".format((1000 - below) / 1000) in result.stderr, result.stderr
    assert "OFF={} P1={}".format(500 + PAD, below) in result.stderr, result.stderr


def test_top_clock_is_the_tables_maximum_wherever_it_sits(gate, tmp_path):
    result = residency_run(gate, tmp_path, [("OFF", 0), ("P1", 0), ("P2", 10), ("P3", 0)], table=(500, 1000, 900))
    assert result.returncode == 0 and "at its 1000 MHz max for 100.00%" in result.stderr, result.stderr


@pytest.mark.parametrize("past, code", [(0, 0), (1, 79)], ids=["idle", "busy"])
def test_time_in_a_state_past_the_table_leaves_the_run_unqualified(gate, tmp_path, past, code):
    result = residency_run(gate, tmp_path, [("OFF", 0), ("P1", 0), ("P2", 1000), ("P3", past)])
    assert result.returncode == code, result.stderr
    assert ("CLOCK_TELEMETRY_UNAVAILABLE: time in GPU states with no known frequency (P3)" in result.stderr) is bool(past)


# The minimum is 0.01s; the run itself lasts longer, so only active ticks can decide.
@pytest.mark.parametrize("active, code", [(24_000, 79), (480_000, 0)], ids=["1ms", "20ms"])
def test_only_active_gpu_time_counts_toward_the_minimum(gate, tmp_path, active, code):
    result = residency_run(gate, tmp_path, [("OFF", 0), ("P1", 0), ("P2", active)], HWGATE_TOP_CLOCK_MIN_ACTIVE="0.01")
    assert result.returncode == code, result.stderr
    assert ("INSUFFICIENT_ACTIVE_TIME" in result.stderr) is (code == 79), result.stderr


def test_counters_that_do_not_cover_the_run_never_pass(gate, tmp_path):
    """A job of 3s whose counters moved by 0.1s, all at the top clock."""
    path = tmp_path / "states.json"
    path.write_text(json.dumps({"table": [500, 1000], "states": [["OFF", 0], ["P1", 0], ["P2", 0]]}))
    after = json.dumps({"table": [500, 1000], "states": [["OFF", 0], ["P1", 0], ["P2", 2_400_000]]})
    job = "import sys, time; time.sleep(3); open(sys.argv[1], 'w').write(sys.argv[2])"
    result = gate("run", "--needs", "gpu", "--stable", "--min-top-clock-residency", "0.99", "--max-wait", "3",
                  "--", sys.executable, "-c", job, str(path), after,
                  HWGATE_FORCE_GPU_STATES=path, HWGATE_TOP_CLOCK_MIN_ACTIVE="0")
    assert result.returncode == 79 and "counters cover 0.1s of a 3." in result.stderr, result.stderr


@pytest.mark.parametrize("cltm, shown", [
    ([("OFF", 0), ("P7", 250), ("NO_CLTM", 750)], "GPU_CLTM outside NO_CLTM for 25.00% of the run: P7=250 NO_CLTM=750"),
    ([("OFF", 0), ("P7", 250)], "CLTM unavailable"),
    (None, "CLTM unavailable (no GPU_CLTM channel)"),
], ids=["reported", "no-NO_CLTM", "no-channel"])
def test_cltm_is_reported_beside_the_verdict_and_never_decides_it(gate, tmp_path, cltm, shown):
    result = residency_run(gate, tmp_path, [("OFF", 0), ("P1", 0), ("P2", 1000)], cltm=cltm)
    assert result.returncode == 0 and shown in result.stderr, result.stderr


def test_cltm_counters_that_do_not_cover_the_run_are_unavailable_not_zero(gate, tmp_path):
    """A 3s job whose GPU counters cover it while CLTM's moved by one tick."""
    path = tmp_path / "states.json"
    states = lambda gpu, no_cltm: {"table": [500, 1000], "states": [["OFF", 0], ["P1", 0], ["P2", gpu]],
                                   "cltm": [["OFF", 0], ["NO_CLTM", no_cltm]]}
    path.write_text(json.dumps(states(0, 0)))
    job = "import sys, time; time.sleep(3); open(sys.argv[1], 'w').write(sys.argv[2])"
    result = gate("run", "--needs", "gpu", "--stable", "--min-top-clock-residency", "0.99", "--max-wait", "3",
                  "--", sys.executable, "-c", job, str(path), json.dumps(states(72_000_000, 1)),
                  HWGATE_FORCE_GPU_STATES=path, HWGATE_TOP_CLOCK_MIN_ACTIVE="0")
    assert result.returncode == 0, result.stderr
    assert "CLTM unavailable (its counters cover 0.0s of a 3." in result.stderr, result.stderr


def test_unreadable_residency_never_passes(gate, tmp_path):
    result = gate("run", "--needs", "gpu", "--stable", "--min-top-clock-residency", "0.5", "--max-wait", "3",
                  "--", "true", HWGATE_FORCE_GPU_STATES=tmp_path / "missing.json")
    assert result.returncode == 79 and "CLOCK_TELEMETRY_UNAVAILABLE" in result.stderr, result.stderr


def test_a_failed_job_keeps_its_exit_status_under_the_residency_check(gate, tmp_path):
    result = residency_run(gate, tmp_path, [("OFF", 0), ("P1", 1000), ("P2", 0)], exit_code=3)
    assert result.returncode == 3 and "UNQUALIFIED" in result.stderr, result.stderr


@pytest.mark.parametrize("args", [["--min-top-clock-residency", "0.99"],
                                  ["--stable", "--min-top-clock-residency", "1.5"],
                                  ["--stable", "--min-top-clock-residency", "0"]],
                         ids=["without-stable", "over-one", "zero"])
def test_min_top_clock_residency_needs_stable_and_a_fraction(gate, args):
    result = gate("run", "--needs", "gpu", *args, "--max-wait", "2", "--", "echo", "ran")
    assert result.returncode == 2 and "ran" not in result.stdout


def test_min_top_clock_residency_needs_the_gpu(gate):
    result = gate("run", "--needs", "cpu", "--stable", "--min-top-clock-residency", "0.99", "--max-wait", "2",
                  "--", "echo", "ran")
    assert result.returncode == 2 and "needs --stable and --needs gpu" in result.stderr


def scripted_watch(monkeypatch, slots, min_ratio=None):
    """A ThrottleWatch on a fake clock against 1000 MHz ceilings, fed samples by the caller."""
    module = load_hwgate()
    clock = [0.0]
    monkeypatch.setenv("HWGATE_FORCE_FREQ", "unused")
    monkeypatch.setattr(module, "time", types.SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(module, "freq_ceilings", lambda: {s: 1000.0 for s in slots})
    monkeypatch.setattr(module, "log", lambda message: None)
    watch = module.ThrottleWatch(slots, 10, min_ratio)

    def feed(seconds_later, **samples):
        clock[0] += seconds_later
        watch.sampler = types.SimpleNamespace(sample=lambda: samples)
        return watch.check(module.NOMINAL)

    return watch, feed


@pytest.mark.parametrize("median, hinted", [(849, True), (850, False)])
def test_the_rerun_hint_starts_below_85_percent_and_reports_busy_share_of_the_run(monkeypatch, median, hinted):
    watch, feed = scripted_watch(monkeypatch, ["gpu"])
    for sample in [(median, 1.0), (median, 1.0), (0, 0.0), (0, 0.0)]:
        feed(1, gpu=sample)
    hint = watch.advice()
    assert bool(hint) is hinted
    if hinted:
        assert "busy 50% of the run" in hint[0], hint


def test_min_freq_ratio_times_each_unit_from_its_last_sample_at_speed(monkeypatch):
    """Recovery restarts the clock, an idle sample does not, and a healthy cpu never clears the gpu's."""
    _, feed = scripted_watch(monkeypatch, ["cpu", "gpu"], 0.85)
    cpu = (1000, 1.0)
    assert feed(0, gpu=(800, 1.0), cpu=cpu) is None    # low from t=0
    assert feed(8, gpu=(850, 1.0), cpu=cpu) is None    # recovered, exactly at 85%
    assert feed(2, gpu=(800, 1.0), cpu=cpu) is None    # low again from t=10
    assert feed(8, gpu=(0, 0.0), cpu=cpu) is None      # idle: still counting
    assert feed(2, gpu=(800, 1.0), cpu=cpu) is None    # 10s: not over the budget
    reason = feed(1, gpu=(800, 1.0), cpu=cpu)          # 11s
    assert reason and reason.startswith("gpu below 85% of its 1000 MHz") and "cpu" not in reason


@pytest.mark.parametrize("args", [["--min-freq-ratio", "0.85"], ["--stable", "--min-freq-ratio", "1.5"]],
                         ids=["without-stable", "not-a-fraction"])
def test_min_freq_ratio_needs_stable_and_a_fraction(gate, args):
    result = gate("run", "--needs", "gpu", *args, "--max-wait", "2", "--", "echo", "ran")
    assert result.returncode == 2 and "ran" not in result.stdout


FAN_HELPER = """#!{python}
import fcntl, os, sys, time
mode = sys.argv[1]
slot_lock = os.path.join(os.environ["HWGATE_STATE_DIR"], "gpu.lock")
if mode == "auto" and os.path.exists(slot_lock):
    # Recorded as plain "auto" only while the run still holds its slot (a waiter never had one).
    with open(slot_lock) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mode = "auto-after-the-slot-was-freed"
        except OSError:
            pass
with open({calls!r}, "a") as f:
    f.write(mode + "\\n")
if mode in {fail!r}:
    sys.exit("no SMC")
if mode in {block!r}:
    time.sleep({block_seconds})
if mode == "full":
    with open({calls!r}, "a") as f:
        f.write("full-done\\n")
if mode == "status":
    print("fans 2, Ftst unlock off")
    print({status!r})
if mode == "max" and {level!r}:
    print("pin: {level}% of max")
"""


@pytest.mark.parametrize("flags, seconds, hinted", [
    (["--stable"], "2", True),
    (["--stable"], "0", False),
    ([], "2", False),
], ids=["long-stable", "short-stable", "long-unstable"])
def test_a_long_stable_run_is_told_to_give_each_case_its_own_run(gate, flags, seconds, hinted):
    result = gate("run", "--needs", "gpu", *flags, "--max-wait", "3", "--", "sleep", seconds,
                  HWGATE_STABLE_SPLIT_HINT="1")
    assert result.returncode == 0, result.stderr
    assert ("its own --stable run" in result.stderr) is hinted, result.stderr


def fake_fan_helper(tmp_path, fail=(), block=(), status="", block_seconds=30, level=None):
    """A helper recording the modes it is run with; it fails those in `fail` and hangs in those in `block`."""
    calls = tmp_path / "fan_calls"
    helper = tmp_path / "hwgate-fan"
    helper.write_text(FAN_HELPER.format(python=sys.executable, calls=str(calls), fail=list(fail),
                                        block=list(block), status=status, block_seconds=block_seconds, level=level))
    helper.chmod(0o755)
    return helper, calls


def fan_calls(calls):
    return calls.read_text().split() if calls.exists() else []


def busy_file(tmp_path, busy=1.0):
    """A forced frequency file whose GPU is `busy`; rewrite it to change the load mid-run."""
    path = tmp_path / "busy.json"
    path.write_text(json.dumps({"gpu": [1000, busy]}))
    return path


@pytest.mark.parametrize("busy, expected", [(1.0, ["max", "auto"]), (0.3, ["auto"]), (0.0, ["auto"])],
                         ids=["busy", "light", "idle"])
def test_a_stable_run_pins_the_fans_only_once_the_job_is_busy(gate, tmp_path, busy, expected):
    helper, calls = fake_fan_helper(tmp_path)
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "4",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=busy_file(tmp_path, busy))
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == expected, result.stderr
    assert ("the job is busy; fans pinned at maximum" in result.stderr) is ("max" in expected), result.stderr


def test_fans_go_back_to_automatic_while_the_job_idles(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path)
    freq = busy_file(tmp_path)
    idle = json.dumps({"gpu": [1000, 0.0]})
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c",
                  "sleep 4; echo '{0}' > {1}.new; mv {1}.new {1}; sleep 4".format(idle, freq),
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=freq, HWGATE_FAN_IDLE_AFTER=1)
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == ["max", "auto"], result.stderr
    assert "the job is idle; fans back on automatic" in result.stderr, result.stderr


def test_an_idle_job_hands_back_fans_it_did_not_pin(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path)
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "5",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=busy_file(tmp_path, 0.0), HWGATE_FAN_IDLE_AFTER=1)
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == ["auto"], result.stderr
    assert "the job is idle; fans back on automatic" in result.stderr, result.stderr


def test_a_failed_hand_back_is_still_owed_at_exit(gate, tmp_path):
    # One idle hand-back fails partway through the run; exit tries again.
    helper, calls = fake_fan_helper(tmp_path, fail=["auto"])
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "5",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=busy_file(tmp_path, 0.0), HWGATE_FAN_IDLE_AFTER=3)
    assert fan_calls(calls) == ["auto", "auto"], result.stderr
    assert "fans back on automatic" not in result.stderr, result.stderr


@pytest.mark.parametrize("needs, readings", [
    ("gpu", None), ("gpu", {"cpu": [3000, 0.0]}), ("gpu,cpu", {"cpu": [3000, 0.0]}),
], ids=["no-sampler", "no-gpu-channel", "idle-cpu-no-gpu-channel"])
def test_without_busy_readings_the_fans_are_pinned(gate, tmp_path, needs, readings):
    helper, calls = fake_fan_helper(tmp_path)
    freq = tmp_path / "freq.json"
    if readings is not None:
        freq.write_text(json.dumps(readings))
    result = gate("run", "--needs", needs, "--stable", "--max-wait", "3", "--", "sleep", "3",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=freq)
    assert fan_calls(calls) == ["max", "auto"], result.stderr
    assert "no busy readings, so the fans are pinned" in result.stderr, result.stderr


@pytest.mark.parametrize("command, expected", [(["false"], ["auto"]), (["/nonexistent/job"], [])],
                         ids=["job-fails", "job-cannot-start"])
def test_the_fans_are_handed_back_however_the_job_ends(gate, tmp_path, command, expected):
    helper, calls = fake_fan_helper(tmp_path)
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", *command, HWGATE_FAN_CMD=helper,
                  HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert result.returncode != 0
    assert fan_calls(calls) == expected, result.stderr


def test_a_failed_pin_still_runs_the_job_and_hands_back_what_it_took(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, fail=["max"])
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c", "sleep 4; echo ran",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert result.returncode == 0 and "ran" in result.stdout
    assert "could not pin the fans: no SMC" in result.stderr
    assert fan_calls(calls) == ["max", "auto"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT], ids=lambda s: s.name)
def test_a_signal_during_the_run_reaches_the_job_and_hands_the_fans_back(gate, tmp_path, sig):
    helper, calls = fake_fan_helper(tmp_path, block=["max"], block_seconds=3)
    termed = tmp_path / "termed"
    wrapper = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c",
         "trap 'touch {}; exit 1' TERM; sleep 30 & wait".format(termed)],
        env=gate.environ(HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=busy_file(tmp_path)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    until = time.time() + 15
    while fan_calls(calls) != ["max"]:
        assert time.time() < until and wrapper.poll() is None, "the pin never started"
        time.sleep(0.05)
    wrapper.send_signal(sig)
    assert wrapper.wait(timeout=20) == 1
    assert fan_calls(calls) == ["max", "auto"]
    assert termed.exists(), "the job was not sent SIGTERM"


def test_without_the_helper_a_stable_run_says_how_to_install_it(gate, tmp_path):
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "echo", "ran",
                  HWGATE_FAN_CMD=tmp_path / "missing" / "hwgate-fan")
    assert result.returncode == 0 and "ran" in result.stdout
    assert "install-fan-helper.sh" in result.stderr


def pinned_report(*targets):
    """Status lines for manual fans of max 5000 rpm at these targets."""
    return "\n".join("fan {}: 4500 rpm (min 1000, max 5000, target {}), manual".format(i, t) for i, t in enumerate(targets))


@pytest.mark.parametrize("report, shown", [
    ("fan 0: 5000 rpm, manual", "pinned at maximum with no --stable run; restore with: "),
    (pinned_report(5000, 4500), "pinned at 90% of maximum with no --stable run; restore with: "),
    ("fan 0: 2000 rpm (min 1000, max 5000, target 2000), auto", None),
])
def test_status_tells_how_to_release_fans_no_stable_run_holds(gate, tmp_path, report, shown):
    helper, _ = fake_fan_helper(tmp_path, status=report)
    status = gate("status", HWGATE_FAN_CMD=helper).stdout
    if shown:
        assert shown + "{} auto".format(helper) in status, status
    else:
        assert "fans:" not in status, status


def test_status_does_not_tell_to_release_fans_a_waiting_job_holds(gate, tmp_path):
    helper, _ = fake_fan_helper(tmp_path, status=pinned_report(4500))
    gate("status")
    with open(tmp_path / "state" / "fans.lock", "a+") as waiter:
        fcntl.flock(waiter, fcntl.LOCK_SH)
        status = gate("status", HWGATE_FAN_CMD=helper).stdout
    assert "fans: pinned at 90% of maximum" in status and "restore with" not in status, status


@pytest.mark.parametrize("report, shown", [
    ("fan 0: 5000 rpm, manual", "at maximum"),
    (pinned_report(5000), "at maximum"),
    (pinned_report(5000, 4000), "at 80% of maximum"),
    (pinned_report(4500, 0), "at 90% of maximum"),
])
def test_status_shows_a_stable_runs_live_fan_level_without_calling_it_left_behind(gate, tmp_path, report, shown):
    helper, _ = fake_fan_helper(tmp_path, status=report)
    gate.background("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "30",
                    HWGATE_FAN_CMD=helper)
    status = gate("status", HWGATE_FAN_CMD=helper).stdout
    assert "fans: pinned {}\n".format(shown) in status, status


@pytest.mark.parametrize("level, shown", [(None, "at maximum"), (100, "at maximum"), (85, "at 85% of maximum")])
def test_a_stable_run_logs_the_level_the_helper_pinned_at(gate, tmp_path, level, shown):
    helper, _ = fake_fan_helper(tmp_path, level=level)
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sleep", "4", HWGATE_FAN_CMD=helper,
                  HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert "the job is busy; fans pinned {}".format(shown) in result.stderr, result.stderr


def heats_up(tmp_path, seconds="6", heat=True):
    """A job that moves the forced thermal state to fair (or leaves it nominal), then keeps running."""
    thermal = tmp_path / "thermal"
    thermal.write_text("0")
    return thermal, ["sh", "-c", "echo {} > {}; sleep {}".format(int(heat), thermal, seconds)]


@pytest.mark.parametrize("level, heat, expected", [
    (90, True, ["max", "full", "full-done", "auto"]),
    (90, False, ["max", "auto"]),
    (None, True, ["max", "auto"]),
    (100, True, ["max", "auto"]),
], ids=["below-max-heats", "below-max-cool", "old-helper-heats", "at-max-heats"])
def test_heat_raises_fans_pinned_below_maximum_once(gate, tmp_path, level, heat, expected):
    helper, calls = fake_fan_helper(tmp_path, level=level)
    thermal, job = heats_up(tmp_path, heat=heat)
    result = gate("run", "--needs", "gpu", "--stable", "--throttle-budget", "30", "--max-wait", "3", "--", *job,
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal, HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == expected, result.stderr
    assert ("fans raised to maximum" in result.stderr) == ("full" in expected), result.stderr


def test_fans_are_handed_back_only_after_a_boost_finishes(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90, block=["full"], block_seconds=3)
    thermal, job = heats_up(tmp_path, seconds="4")
    result = gate("run", "--needs", "gpu", "--stable", "--throttle-budget", "30", "--max-wait", "3", "--", *job,
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal, HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == ["max", "full", "full-done", "auto"], result.stderr


def test_a_hand_back_still_queued_when_the_job_ends_is_not_lost(gate, tmp_path):
    # The boost is still running when the job exits, so the hand-back the idle job asked for is still queued.
    helper, calls = fake_fan_helper(tmp_path, level=90, block=["full"], block_seconds=12)
    thermal = tmp_path / "thermal"
    thermal.write_text("0")
    freq = busy_file(tmp_path)
    idle = json.dumps({"gpu": [1000, 0.0]})
    result = gate("run", "--needs", "gpu", "--stable", "--throttle-budget", "30", "--max-wait", "3", "--", "sh", "-c",
                  "sleep 3; echo 1 > {2}; sleep 1; echo '{0}' > {1}.new; mv {1}.new {1}; sleep 6".format(
                      idle, freq, thermal),
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal, HWGATE_FORCE_FREQ=freq,
                  HWGATE_FAN_IDLE_AFTER=1)
    assert result.returncode == 0, result.stderr
    assert fan_calls(calls) == ["max", "full", "full-done", "auto"], result.stderr


def test_a_slow_boost_does_not_hold_up_the_watch(gate, tmp_path):
    """The timeout kill lands while the boost is still running; only handing the fans back waits for it."""
    helper, calls = fake_fan_helper(tmp_path, level=90, block=["full"], block_seconds=10)
    thermal, _ = heats_up(tmp_path)
    job = ["sh", "-c", "trap 'echo killed >> {0}; exit 1' TERM; echo 1 > {1}; sleep 30 & wait".format(calls, thermal)]
    result = gate("run", "--needs", "gpu", "--stable", "--throttle-budget", "30", "--timeout", "6", "--max-wait", "3",
                  "--", *job, HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal,
                  HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert "timeout after 6.0s" in result.stderr, result.stderr
    assert fan_calls(calls) == ["max", "full", "killed", "full-done", "auto"], result.stderr


def test_a_refused_boost_is_reported_once_and_the_run_goes_on(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90, fail=["full"])
    thermal, job = heats_up(tmp_path)
    result = gate("run", "--needs", "gpu", "--stable", "--throttle-budget", "30", "--max-wait", "3", "--", *job,
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal, HWGATE_FORCE_FREQ=busy_file(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("fans could not be raised to maximum (no SMC)") == 1, result.stderr
    assert fan_calls(calls) == ["max", "full", "auto"], result.stderr


def test_a_running_job_does_not_hand_back_fans_another_job_holds(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path)
    freq = busy_file(tmp_path)
    idle = json.dumps({"gpu": [1000, 0.0]})
    gate("status")
    with open(tmp_path / "state" / "fans.lock", "a+") as other:
        fcntl.flock(other, fcntl.LOCK_SH)
        result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "3", "--", "sh", "-c",
                      "sleep 4; echo '{0}' > {1}.new; mv {1}.new {1}; sleep 3".format(idle, freq),
                      HWGATE_FAN_CMD=helper, HWGATE_FORCE_FREQ=freq, HWGATE_FAN_IDLE_AFTER=1)
    assert fan_calls(calls) == ["max"], result.stderr
    assert "fans stay pinned for another --stable job" in result.stderr, result.stderr


def test_a_nested_job_is_charged_what_it_declares_beyond_its_parent(gate):
    result = gate("run", "--needs", "cpu", "--cpus", "2", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--cpus", "8", "--", sys.executable, str(HWGATE), "status")
    assert result.returncode == 0, result.stderr
    assert "8/8 cores" in result.stdout, result.stdout
    # The extra charge is cores only: one job is still one seat, or two such jobs fill a slot.
    assert "cpu: 1 of 6 jobs" in result.stdout, result.stdout


def nested_lease(gate):
    until = time.time() + 10
    while True:
        nested = []
        for path in gate.leases.glob("*.json"):
            try:
                nested.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                pass  # caught mid-rewrite; the next poll reads it whole
        nested = [lease for lease in nested if lease.get("slots") == [] and lease.get("child_pid")]
        if nested:
            return nested[0]
        assert time.time() < until, "the nested job's lease never appeared"
        time.sleep(0.05)


def test_kill_points_a_nested_job_at_the_job_holding_the_slot(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "2", "--", "sh", "-c",
                    "{} {} run --needs cpu --cpus 4 -- sleep 20; true".format(sys.executable, HWGATE))
    result = gate("kill", str(nested_lease(gate)["child_pid"]), "--reason", "oom")
    assert result.returncode == 1 and "is a job nested inside job" in result.stderr, result.stderr


def test_kill_of_a_job_that_execs_a_nested_one_kills_it_once(gate, tmp_path):
    holder = gate.background("run", "--needs", "cpu", "--cpus", "2", "--", sys.executable, str(HWGATE),
                             "run", "--needs", "cpu", "--cpus", "4", "--", "sleep", "20")
    result = gate("kill", str(nested_lease(gate)["child_pid"]), "--reason", "oom")
    assert result.returncode == 0, result.stderr
    assert holder.wait(timeout=20) == 80
    assert [e["event"] for e in overrides(tmp_path)] == ["killed"]


def test_a_nested_job_whose_extra_cores_fit_still_runs(gate):
    """The charge must not turn into a refusal on the one path that cannot wait."""
    result = gate("run", "--needs", "cpu", "--cpus", "2", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--cpus", "5", "--", "echo", "ran")
    assert result.returncode == 0, result.stderr
    assert "ran" in result.stdout


def test_a_nested_job_sizes_its_thread_pools_to_its_own_declaration(gate):
    """Thread counts hwgate gave the enclosing job would oversubscribe this one."""
    result = gate("run", "--needs", "cpu", "--cpus", "8", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--cpus", "2", "--", "sh", "-c",
                  "echo $HWGATE_CPUS $OMP_NUM_THREADS $RAYON_NUM_THREADS")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["2", "2", "2"]


def test_the_nested_shortcut_still_hands_the_job_what_it_declared(gate):
    result = gate("run", "--needs", "cpu", "--", sys.executable, str(HWGATE),
                  "run", "--needs", "cpu", "--cpus", "2", "--", "sh", "-c",
                  "echo $HWGATE_CPUS $OMP_NUM_THREADS")
    assert result.returncode == 0
    assert result.stdout.split() == ["2", "2"]


def test_stable_is_refused_from_a_scrubbed_environment_inside_a_job(gate):
    """The ledger answers when the variables are gone, as it does for barriers."""
    result = gate("run", "--needs", "cpu", "--", "sh", "-c",
                  "exec env -u HWGATE_HELD -u HWGATE_HELD_CPUS "
                  "{} {} run --needs gpu --stable --max-wait 2 -- echo measured"
                  .format(sys.executable, HWGATE), HWGATE_COOLDOWN=0)
    assert result.returncode == 2
    assert "--stable cannot run inside another gated job" in result.stderr
    assert "measured" not in result.stdout


def test_stable_is_refused_by_an_inherited_variable_with_no_lease_behind_it(gate):
    """A shell outliving its job still says it holds a slot, and is taken at its word.

    Nothing in the ledger corroborates it, so this is the one case where the two
    signals disagree. Refusing costs a message; admitting costs measurements taken
    beside whatever that shell is still running.
    """
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "2", "--", "echo", "measured",
                  HWGATE_HELD="cpu", HWGATE_COOLDOWN=0)
    assert result.returncode == 2
    assert "--stable cannot run inside another gated job" in result.stderr


def test_declared_cores_never_hold_a_job_back(gate):
    """Every seat fills whatever is declared, more cores than the machine has included; the next job waits for a seat."""
    for cpus in (["--cpus", "99"], ["--cpus", "8"], [], [], []):
        gate.background("run", "--needs", "cpu", *cpus, "--", "sleep", "20")
    last = gate("run", "--needs", "cpu", "--cpus", "99", "--max-wait", "0.2", "--", "sh", "-c", "echo $HWGATE_CPUS")
    assert last.returncode == 0 and last.stdout.strip() == "99", last.stderr
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    full = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "true")
    assert full.returncode == 75 and "cpu slot is full: 6 of 6 jobs" in full.stderr, full.stderr
    # Zero is not a small declaration: read as one, it would quietly become "undeclared".
    assert gate("run", "--needs", "cpu", "--cpus", "0", "--", "true").returncode == 2


def test_admission_never_hands_out_more_than_the_seats(gate):
    """Two jobs must not both take the same free seat."""
    jobs = [subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--max-wait", "20", "--", "sleep", "1"],
                             env=gate.environ(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(12)]
    try:
        peak = 0
        while any(job.poll() is None for job in jobs):
            peak = max(peak, sum(1 for p in gate.leases.glob("*.json") if reserved_cores(p)))
            assert peak <= SEATS, "handed out {} of {} seats".format(peak, SEATS)
        assert peak >= 2, "the run never overlapped, so it proves nothing"
    finally:
        for job in jobs:
            job.kill()
            job.wait()


def test_a_negative_core_count_in_a_lease_reads_as_none(tmp_path):
    path = tmp_path / "4242-neg.json"
    path.write_text(json.dumps({"cpus": -100, "slots": ["cpu"]}))
    assert load_hwgate().read_lease(str(path))["cpus"] == 0


def test_the_cpu_slot_also_stops_at_six_jobs(gate):
    """The seat limit is a property of a slot, not something the gpu path does."""
    for _ in range(SEATS):
        gate.background("run", "--needs", "cpu", "--cpus", "1", "--", "sleep", "20")
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.2", "--", "true")
    assert result.returncode == 75
    assert "cpu slot is full: 6 of 6 jobs" in result.stderr


def test_a_lease_that_cannot_be_read_occupies_a_seat(gate):
    """Conservative on seats as well as on cores: a torn read must not free a seat.

    Asserted through admission rather than through `status`, because what matters is
    that the seat is not handed out twice.
    """
    for _ in range(SEATS - 1):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    damaged = gate.leases / "damaged.json"
    damaged.write_text("{ truncated")
    holder = hold_lease(damaged, 20)
    try:
        # Declares nothing, so the budget cannot answer and only the seat count can.
        result = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
        assert result.returncode == 75
        assert "gpu slot is full: 6 of 6 jobs" in result.stderr
    finally:
        holder.kill()
        holder.wait()


def test_a_barrier_follows_the_slot_that_is_actually_blocking(gate):
    """A barrier is held only while that slot is in the way, and is dropped otherwise.

    The waiter is alive and still waiting throughout, so this covers the stretch the
    kernel's cleanup on exit cannot: a barrier left on a slot that has gone quiet
    would keep new jobs off it for as long as the waiter runs.
    """
    sharer = gate.background("run", "--needs", "gpu", "--", "sleep", "3")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu,cpu", "--stable",
         "--max-wait", "25", "--", "true"],
        env=gate.environ(HWGATE_COOLDOWN=0), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    try:
        wait_for_barrier(gate, "gpu")
        # Admitted while the barrier sits on the other slot (by priority, as later sharers of its own wait behind it).
        gate.background("run", "--needs", "cpu", "--priority", "1", "--", "sleep", "20")
        sharer.wait(timeout=20)
        wait_for_barrier(gate, "cpu")
        assert lock_is_free(gate.leases.parent / "gpu.barrier"), "the gpu barrier outlived its sharer"
        assert waiter.poll() is None, "the waiter stopped waiting, so this proves nothing"
    finally:
        waiter.kill()
        waiter.wait()


def test_a_job_joining_a_busy_slot_is_told_who_else_is_on_it(gate):
    """A shared run is slower than a lone one, and nothing else in the output says so.

    The line has to name the jobs, not just count them: the reason to read it is to
    decide whether to wait for them or accept the contention.
    """
    gate.background("run", "--needs", "gpu,cpu", "--cpus", "2", "--", "sleep", "20")
    gate.background("run", "--needs", "gpu,cpu", "--cpus", "3", "--", "sleep", "21")
    result = gate("run", "--needs", "gpu,cpu", "--cpus", "1", "--max-wait", "5", "--", "echo", "ran")
    assert result.returncode == 0, result.stderr
    assert "ran" in result.stdout
    assert "gpu: 3 of 6 seats taken, alongside pid " in result.stderr
    # The core figure counts this job too, or it understates what the slot is carrying.
    assert "cpu: 3 of 6 seats taken, 6 of 8 cores declared, alongside pid " in result.stderr
    # Each of the two other jobs, on each of the two slots.
    assert result.stderr.count("sleep 20") == 2 and result.stderr.count("sleep 21") == 2, result.stderr


def test_a_job_that_has_a_slot_to_itself_is_told_nothing(gate):
    """Every gated job would otherwise carry a line saying it shares with nobody."""
    alone = gate("run", "--needs", "gpu,cpu", "--cpus", "2", "--", "true")
    assert "seats taken" not in alone.stderr, alone.stderr
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    other_slot = gate("run", "--needs", "gpu", "--max-wait", "5", "--", "true")
    assert "seats taken" not in other_slot.stderr, other_slot.stderr


def full_pipe():
    """A pipe whose buffer is already full, so the next write to it blocks."""
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)
    try:
        while True:
            os.write(write_end, b"x" * 4096)
    except BlockingIOError:
        pass
    os.set_blocking(write_end, True)
    return read_end, write_end


@pytest.mark.parametrize("stalled", [
    # Long enough that its lease is still there to be seen once it has started.
    pytest.param(["run", "--needs", "gpu", "--", "sleep", "2"], id="joining-a-busy-slot"),
    pytest.param(["run", "--needs", "gpu", "--stable", "--max-wait", "30", "--", "true"],
                 id="raising-a-barrier"),
])
def test_a_stderr_nobody_is_reading_holds_nothing_up(gate, stalled):
    """A caller that reads a captured stderr only at the end can leave the pipe full.

    A write that waited for it would hold whatever hwgate held at that moment: the admit
    lock, stopping every hwgate on the machine, or a barrier, turning away every new job
    on that slot. Neither the job itself nor anyone else may wait on that reader.
    """
    holder = gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    read_end, write_end = full_pipe()
    proc = subprocess.Popen([sys.executable, str(HWGATE)] + stalled, env=gate.environ(HWGATE_COOLDOWN=0),
                            stdout=subprocess.DEVNULL, stderr=write_end)
    os.close(write_end)
    barrier = gate.leases.parent / "gpu.barrier"
    try:
        # Establish that it met the holder: it took a seat beside it, or raised a barrier.
        until = time.time() + 10
        while (len(list(gate.leases.glob("*.json"))) < 2
               and not (barrier.exists() and not lock_is_free(barrier))):
            assert proc.poll() is None, "it finished without meeting the holder"
            assert time.time() < until, "it never met the holder"
            time.sleep(0.02)
        holder.terminate()
        result = gate("run", "--needs", "gpu", "--max-wait", "8", "--", "echo", "ran")
        assert result.returncode == 0, result.stderr
        assert "ran" in result.stdout
        assert proc.wait(timeout=10) == 0
    finally:
        proc.kill()
        proc.wait()
        os.close(read_end)


@pytest.mark.parametrize("ahead", [
    pytest.param(["run", "--needs", "gpu", "--", "sleep", "20"], id="admitted-beside-a-sharer"),
    pytest.param(["run", "--needs", "gpu", "--stable", "--", "sleep", "1.5"], id="admitted-after-waiting"),
])
def test_a_stderr_whose_reader_has_gone_does_not_cost_the_run(gate, ahead):
    """hwgate's messages are only information, whichever one finds the reader gone."""
    gate.background(*ahead, HWGATE_COOLDOWN=0)
    read_end, write_end = os.pipe()
    os.close(read_end)
    proc = subprocess.run([sys.executable, str(HWGATE), "run", "--needs", "gpu", "--max-wait", "15", "--",
                           "sh", "-c", "echo ran; exit 3"],
                          env=gate.environ(), stdout=subprocess.PIPE, stderr=write_end, text=True,
                          timeout=30)
    os.close(write_end)
    assert "ran" in proc.stdout
    # The job's own status, not the 120 Python reports when stderr cannot be flushed at exit.
    assert proc.returncode == 3

def test_a_refusal_names_the_jobs_on_the_slot_not_a_stale_holder_record(gate):
    """A whole-slot job killed with its wrapper leaves its record behind; sharers never
    overwrite it, so a message trusting it would send someone after a dead pid."""
    gate("status")
    (gate.leases.parent / "gpu.json").write_text(json.dumps(
        {"child_pid": 999999, "started": time.time(), "cmd": "a stable job long gone"}))
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    result = gate("run", "--needs", "gpu", "--max-wait", "0.2", "--", "true")
    assert result.returncode == 75
    assert "long gone" not in result.stderr, result.stderr
    assert result.stderr.count("sleep 20") >= 3


def test_no_signal_to_a_group_crashes_on_the_eperm_macos_gives_for_exited_members(monkeypatch):
    """macOS answers EPERM, not ESRCH, for a group left with only exited members.

    That is a group with nothing to kill. Treated as an error, it crashed the wrapper
    after the job had finished, or an admission that was reaping an abandoned job.
    It depends on how fast launchd reaps, so it is pinned here rather than raced for.
    """
    module = load_hwgate()

    def refuse(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(module.os, "killpg", refuse)
    module.kill_group(12345, signal.SIGKILL)
    # Past its deadline, wrapper gone, group reported alive: the reaper signals it.
    module.reap_abandoned({"deadline": 1, "wrapper_pid": 999999, "pgid": 12345,
                           "child_pid": 999998}, "gpu job")


def test_nothing_is_written_while_the_admit_lock_is_held(monkeypatch, tmp_path):
    """Even a bounded write would be waited out by every hwgate on the machine."""
    module = load_hwgate()
    monkeypatch.setattr(module, "STATE_DIR", str(tmp_path))
    written = []
    monkeypatch.setattr(module.os, "write", lambda fd, data: written.append(
        (data, lock_is_free(tmp_path / "admit.lock"))) or len(data))
    with module.admit_lock() as locked:
        assert locked
        module.log("under the lock")
    module.log("after it")
    # Each message is written, in order, and only once the lock is free.
    assert written == [(b"hwgate: under the lock\n", True), (b"hwgate: after it\n", True)]


def test_status_runs_nothing_external_while_holding_the_admit_lock(monkeypatch, tmp_path, capsys):
    """An unreadable lease is charged the whole budget, which may ask sysctl; under the
    lock, a slow answer would be waited out by every hwgate on the machine."""
    module = load_hwgate()
    monkeypatch.setattr(module, "STATE_DIR", str(tmp_path))
    monkeypatch.delenv("HWGATE_CPU_BUDGET", raising=False)
    (tmp_path / "leases").mkdir()
    (tmp_path / "admit.lock").touch()
    torn = tmp_path / "leases" / "4242-torn.json"
    torn.write_text("{ truncated")
    asked = []
    monkeypatch.setattr(module, "sysctl", lambda name: asked.append(lock_is_free(tmp_path / "admit.lock")) or 12)
    holder = hold_lease(torn)
    try:
        module.cmd_status(types.SimpleNamespace(full=False, live=None))
    finally:
        holder.kill()
        holder.wait()
    assert "budget: 12/12 cores declared" in capsys.readouterr().out
    assert asked and all(asked)


@pytest.mark.parametrize("recorded, now, reaped", [
    pytest.param("Wed Oct  1 21:00:00 2026", "Wed Oct  1 21:00:00 2026", True, id="identified"),
    pytest.param("Wed Oct  1 21:00:00 2026", "Wed Oct  1 22:00:00 2026", False, id="pid-reused"),
    pytest.param(None, None, False, id="unknown-both-times"),
    pytest.param("Wed Oct  1 21:00:00 2026", None, False, id="unknown-now"),
])
def test_an_abandoned_job_is_reaped_only_when_ps_identifies_it(monkeypatch, recorded, now, reaped):
    """Two start times ps could not give are not a match: the pid may belong to anyone."""
    module = load_hwgate()
    killed = []
    monkeypatch.setattr(module, "pid_alive", lambda pid: pid != 111)
    monkeypatch.setattr(module, "group_alive", lambda pgid: True)
    monkeypatch.setattr(module, "process_start", lambda pid: now)
    monkeypatch.setattr(module.os, "killpg", lambda pgid, sig: killed.append(pgid))
    module.reap_abandoned({"deadline": 1, "wrapper_pid": 111, "pgid": 222, "child_pid": 222,
                           "child_start": recorded}, "gpu job")
    assert killed == ([222] if reaped else [])


def queued_waiter(gate, *args, **extra):
    """A hwgate run that waits in the queue, returned once status lists it."""
    proc = subprocess.Popen([sys.executable, str(HWGATE), "run", *args], env=gate.environ(**extra),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_for_status(gate, " pid {}:".format(proc.pid))
    return proc


def test_stable_jobs_start_in_arrival_order_whatever_slots_they_claim(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    earlier = queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "25", "--", "true", HWGATE_COOLDOWN=0)
    try:
        later = gate("run", "--needs", "cpu", "--stable", "--max-wait", "0.5", "--", "echo", "ran", HWGATE_COOLDOWN=0)
        assert later.returncode == 75, later.stderr
        assert "pid {} has waited longer and goes first".format(earlier.pid) in later.stderr, later.stderr
    finally:
        earlier.kill()
        earlier.wait()


def test_a_waiting_higher_priority_job_holds_back_jobs_needing_its_slots(gate):
    """The stable waiter waits behind another --stable job on the cpu, so the gpu is free."""
    gate.background("run", "--needs", "cpu", "--stable", "--", "sleep", "20", HWGATE_COOLDOWN=0)
    high = queued_waiter(gate, "--needs", "gpu", "--stable", "--priority", "1", "--max-wait", "25", "--", "true",
                         HWGATE_COOLDOWN=0)
    try:
        low = gate("run", "--needs", "gpu", "--max-wait", "0.5", "--", "echo", "ran")
        assert low.returncode == 75 and "pid {} has priority 1 and goes first".format(high.pid) in low.stderr, low.stderr
        equal = gate("run", "--needs", "gpu", "--priority", "1", "--max-wait", "0.5", "--", "echo", "ran")
        assert equal.returncode == 0 and "ran" in equal.stdout, equal.stderr
        # A nested job is exempt: whoever outranks it may be waiting on its own parent.
        nested = gate("run", "--needs", "gpu,cpu", "--max-wait", "0.5", "--", "echo", "ran", HWGATE_HELD="cpu")
        assert nested.returncode == 0 and "ran" in nested.stdout, nested.stderr
        # And so is the user's override, which starts past every queue check.
        override = gate("run", "--needs", "gpu", "--max-wait", "5", "--user-override", "now", "--", "echo", "ran")
        assert override.returncode == 0 and "ran" in override.stdout, override.stderr
    finally:
        high.kill()
        high.wait()


def test_a_higher_priority_waiter_does_not_hold_back_other_slots(gate):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    high = queued_waiter(gate, "--needs", "gpu", "--priority", "5", "--max-wait", "25", "--", "true")
    try:
        other = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "0.5", "--", "echo", "ran")
        assert other.returncode == 0 and "ran" in other.stdout, other.stderr
    finally:
        high.kill()
        high.wait()


def test_a_lower_priority_barrier_gives_way_to_a_higher_priority_sharer(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--", "sleep", "20")
    low = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--stable", "--max-wait", "25",
                            "--", "true"], env=gate.environ(HWGATE_COOLDOWN=0),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_barrier(gate, "cpu")
        high = gate("run", "--needs", "cpu", "--cpus", "1", "--priority", "1", "--max-wait", "15", "--", "echo", "ran")
        assert high.returncode == 0 and "ran" in high.stdout, high.stderr
    finally:
        low.kill()
        low.wait()


@pytest.mark.parametrize("priority, deferred", [("0", True), ("1", False)])
def test_a_stable_job_waits_behind_an_earlier_waiter_of_its_priority(gate, priority, deferred):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    waiter = queued_waiter(gate, "--needs", "gpu", "--max-wait", "25", "--", "true")
    try:
        stable = gate("run", "--needs", "gpu", "--stable", "--priority", priority, "--max-wait", "1", "--", "true",
                      HWGATE_COOLDOWN=0)
        assert stable.returncode == 75, stable.stderr
        said = "pid {} has waited longer and goes first".format(waiter.pid)
        assert (said in stable.stderr) is deferred, stable.stderr
    finally:
        waiter.kill()
        waiter.wait()


def test_a_stable_job_at_the_front_holds_back_later_sharers(gate):
    """Sharers arriving after it wait, so a stream of them cannot keep it out."""
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--", "sleep", "20")
    stable = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--stable", "--max-wait", "25",
                               "--", "true"], env=gate.environ(HWGATE_COOLDOWN=0),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_barrier(gate, "cpu")
        sharer = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "2", "--", "echo", "ran")
        assert sharer.returncode == 75 and "pid {} has waited longer".format(stable.pid) in sharer.stderr, sharer.stderr
    finally:
        stable.kill()
        stable.wait()


@pytest.mark.parametrize("priority, stable_first", [("0", True), ("1", True)])
def test_status_lists_waiters_by_arrival_within_a_priority(gate, priority, stable_first):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    stable = queued_waiter(gate, "--needs", "gpu", "--stable", "--priority", priority, "--max-wait", "25", "--",
                           "true", HWGATE_COOLDOWN=0)
    plain = queued_waiter(gate, "--needs", "gpu", "--max-wait", "25", "--", "true")
    try:
        status = wait_for_status(gate, "queue: 2 waiting")
        stable_at, plain_at = status.index("pid {}:".format(stable.pid)), status.index("pid {}:".format(plain.pid))
        assert (stable_at < plain_at) is stable_first, status
    finally:
        for proc in (stable, plain):
            proc.kill()
            proc.wait()


def test_status_lists_waiters_by_priority(gate):
    gate.background("run", "--needs", "gpu", "--stable", "--", "sleep", "20", HWGATE_COOLDOWN=0)
    first = queued_waiter(gate, "--needs", "gpu", "--max-wait", "25", "--", "true")
    second = queued_waiter(gate, "--needs", "gpu", "--priority", "2", "--max-wait", "25", "--", "true")
    try:
        status = wait_for_status(gate, "queue: 2 waiting")
        assert status.index("pid {}:".format(second.pid)) < status.index("pid {}:".format(first.pid)), status
        line = next(line for line in status.splitlines() if "pid {}:".format(second.pid) in line)
        assert line.startswith("  #1 ") and "priority 2" in line, status
    finally:
        for proc in (first, second):
            proc.kill()
            proc.wait()


def test_paused_stable_jobs_wait_while_others_run(gate):
    assert gate("pause-stable", "--reason", "bench on the other mac").returncode == 0
    stable = gate("run", "--needs", "gpu", "--stable", "--max-wait", "1", "--", "echo", "ran")
    assert stable.returncode == 75 and "ran" not in stable.stdout, stable.stderr
    assert "new --stable jobs are paused (bench on the other mac)" in stable.stderr, stable.stderr
    plain = gate("run", "--needs", "gpu", "--max-wait", "1", "--", "echo", "ran")
    assert plain.returncode == 0 and "ran" in plain.stdout, plain.stderr
    assert "new --stable jobs are paused (bench on the other mac)" in gate("status").stdout
    override = gate("run", "--needs", "gpu", "--stable", "--max-wait", "5", "--user-override", "now", "--",
                    "echo", "ran")
    assert override.returncode == 0 and "ran" in override.stdout, override.stderr


def test_resume_lets_a_waiting_stable_job_start(gate):
    assert gate("pause-stable").returncode == 0
    waiter = queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "25", "--", "true")
    resumed = gate("resume-stable")
    assert resumed.returncode == 0 and "may start again" in resumed.stdout
    assert waiter.wait(timeout=15) == 0
    assert "paused" not in gate("status").stdout
    assert "were not paused" in gate("resume-stable").stdout


def test_a_paused_stable_waiter_does_not_hold_back_lower_priorities(gate):
    assert gate("pause-stable").returncode == 0
    waiter = queued_waiter(gate, "--needs", "gpu", "--stable", "--priority", "1", "--max-wait", "25", "--", "true")
    try:
        plain = gate("run", "--needs", "gpu", "--max-wait", "1", "--", "echo", "ran")
        assert plain.returncode == 0 and "ran" in plain.stdout, plain.stderr
    finally:
        waiter.kill()
        waiter.wait()


@pytest.mark.parametrize("content", ["{not json", "null", '{"since": "unknown"}', '{"since": true}', '{"since": 1' + "0" * 400 + "}", "[" * 100000])
def test_an_unreadable_pause_still_pauses(gate, tmp_path, content):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / "stable-paused").write_text(content)
    status = gate("status").stdout
    assert "new --stable jobs are paused (unreadable pause file); hwgate resume-stable" in status, status
    stable = gate("run", "--needs", "gpu", "--stable", "--max-wait", "1", "--", "true")
    assert stable.returncode == 75 and "unreadable pause file" in stable.stderr, stable.stderr


def test_pause_is_published_under_the_admission_lock(gate, tmp_path):
    state = tmp_path / "state"
    gate("status")  # creates the state dir
    with open(state / "admit.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pause = subprocess.Popen([sys.executable, str(HWGATE), "pause-stable"], env=gate.environ(),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(1.5)
        assert not (state / "stable-paused").exists()
        fcntl.flock(lock, fcntl.LOCK_UN)
    assert pause.wait(timeout=15) == 0
    assert (state / "stable-paused").exists()


def test_jobs_start_in_arrival_order_within_a_priority(gate):
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    earlier = queued_waiter(gate, "--needs", "cpu", "--stable", "--max-wait", "25", "--", "true", HWGATE_COOLDOWN=0)
    try:
        # A seat is free, but the earlier waiter goes first.
        later = gate("run", "--needs", "cpu", "--cpus", "1", "--max-wait", "1", "--", "echo", "ran")
        assert later.returncode == 75, later.stderr
        assert "pid {} has waited longer and goes first".format(earlier.pid) in later.stderr, later.stderr
    finally:
        earlier.kill()
        earlier.wait()


def test_an_earlier_stable_waiter_does_not_hold_back_later_shared_work(gate):
    gate.background("run", "--needs", "cpu", "--stable", "--", "sleep", "20", HWGATE_COOLDOWN=0)
    stable = queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "25", "--", "true", HWGATE_COOLDOWN=0)
    try:
        later = gate("run", "--needs", "gpu", "--max-wait", "1", "--", "echo", "ran")
        assert later.returncode == 0 and "ran" in later.stdout, later.stderr
    finally:
        stable.kill()
        stable.wait()


@pytest.mark.parametrize("thermal, paused, expected", [
    ("1", False, ["max", "auto"]),
    ("0", False, []),
    ("1", True, []),
], ids=["fair", "nominal", "paused"])
def test_a_stable_job_waiting_for_nominal_pins_the_fans(gate, tmp_path, thermal, paused, expected):
    helper, calls = fake_fan_helper(tmp_path, level=90)
    if paused:
        assert gate("pause-stable").returncode == 0
    if thermal == "0":
        for _ in range(SEATS):
            gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "2", "--", "true",
                  HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal)
    assert result.returncode == 75, result.stderr
    assert fan_calls(calls) == expected, result.stderr
    assert ("fans pinned at 90% of maximum while it waits for nominal heat" in result.stderr) is bool(expected)


def test_pausing_stable_admission_hands_back_a_waiters_pin(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90)
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "20", "--", "true"],
        env=gate.environ(HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=1),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    until = time.time() + 15
    while fan_calls(calls) != ["max"]:
        assert time.time() < until and waiter.poll() is None, "the waiting pin never happened"
        time.sleep(0.05)
    assert gate("pause-stable").returncode == 0
    until = time.time() + 15
    while fan_calls(calls) != ["max", "auto"]:
        assert time.time() < until and waiter.poll() is None, fan_calls(calls)
        time.sleep(0.05)
    time.sleep(1)  # the helper records auto before the waiter logs it
    waiter.terminate()
    _, err = waiter.communicate(timeout=20)
    assert fan_calls(calls) == ["max", "auto"], err
    assert "admission is paused; fans back on automatic" in err, err


def test_a_paused_waiter_keeps_owing_a_hand_back_that_failed(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90, fail=["auto"])
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "20", "--", "true"],
        env=gate.environ(HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=1),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    until = time.time() + 15
    while fan_calls(calls) != ["max"]:
        assert time.time() < until and waiter.poll() is None, "the waiting pin never happened"
        time.sleep(0.05)
    assert gate("pause-stable").returncode == 0
    until = time.time() + 15
    while "auto" not in fan_calls(calls):
        assert time.time() < until and waiter.poll() is None, fan_calls(calls)
        time.sleep(0.05)
    waiter.terminate()
    _, err = waiter.communicate(timeout=20)
    assert fan_calls(calls).count("auto") >= 2, err


def test_a_waiter_hands_back_its_pin_once_the_heat_is_nominal(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90)
    thermal = tmp_path / "thermal"
    thermal.write_text("1")
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "20", "--", "true"],
        env=gate.environ(HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=thermal),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    until = time.time() + 15
    while fan_calls(calls) != ["max"]:
        assert time.time() < until and waiter.poll() is None, "the waiting pin never happened"
        time.sleep(0.05)
    thermal.write_text("0")
    until = time.time() + 15
    while fan_calls(calls) != ["max", "auto"]:
        assert time.time() < until and waiter.poll() is None, fan_calls(calls)
        time.sleep(0.05)
    time.sleep(1)  # the helper records auto before the waiter logs it
    waiter.terminate()
    _, err = waiter.communicate(timeout=20)
    assert fan_calls(calls) == ["max", "auto"], err
    assert "the heat is back to nominal; fans back on automatic" in err, err


def test_a_signal_while_a_waiter_hands_back_its_pin_still_hands_it_back(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90, block=["auto"], block_seconds=3)
    waiter = subprocess.Popen(
        [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--max-wait", "30", "--", "true"],
        env=gate.environ(HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=1),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    until = time.time() + 15
    while fan_calls(calls) != ["max"]:
        assert time.time() < until and waiter.poll() is None, "the waiting pin never happened"
        time.sleep(0.05)
    assert gate("pause-stable").returncode == 0
    until = time.time() + 15
    while fan_calls(calls) != ["max", "auto"]:
        assert time.time() < until and waiter.poll() is None, fan_calls(calls)
        time.sleep(0.05)
    waiter.terminate()
    waiter.communicate(timeout=20)
    assert fan_calls(calls) == ["max", "auto", "auto"]


def test_a_waiter_leaves_fans_another_job_holds_alone(gate, tmp_path):
    helper, calls = fake_fan_helper(tmp_path, level=90)
    gate("status")
    with open(tmp_path / "state" / "fans.lock", "a+") as other:
        fcntl.flock(other, fcntl.LOCK_SH)
        result = gate("run", "--needs", "gpu", "--stable", "--max-wait", "2", "--", "true",
                      HWGATE_FAN_CMD=helper, HWGATE_FORCE_THERMAL=1)
    assert result.returncode == 75, result.stderr
    assert fan_calls(calls) == [], result.stderr


def test_status_reports_the_current_frequency(gate, tmp_path):
    freq = tmp_path / "freq.json"
    freq.write_text(json.dumps({"gpu": [1000, 0.5], "cpu": [0, 0]}))
    status = gate("status", HWGATE_FORCE_FREQ=freq).stdout
    assert "frequency now: cpu idle; gpu 1000 MHz, 50% busy" in status, status


def test_mem_size_reads_binary_units_and_a_bare_number_as_gib():
    hw = load_hwgate()
    assert [hw.mem_size(t) for t in ("24G", "24GB", "24GiB", "512M", "1.5T", "8")] == [
        24 << 30, 24 << 30, 24 << 30, 512 << 20, 3 << 39, 8 << 30]
    for bad in ("0", "2X", "-1G", "G", "24B", "0.5M", "0.0000001M", "1" + "0" * 400 + "G"):
        with pytest.raises(hw.argparse.ArgumentTypeError):
            hw.mem_size(bad)


def test_memory_counts_free_cache_and_purgeable_pages_as_available(monkeypatch):
    hw = load_hwgate()
    monkeypatch.delenv("HWGATE_FORCE_MEMORY", raising=False)
    monkeypatch.setattr(hw, "vm_counts", lambda: (64 << 30, 16384, {
        "free": 100000, "file": 300000, "purgeable": 50000, "app": 250000, "compressed": 3 << 30}))
    # Purgeable app memory is already available, so only the rest, and the compressor's RAM, is left for swap to free.
    assert hw.memory() == (64 << 30, (100000 + 300000 + 50000) * 16384, (250000 - 50000) * 16384 + (3 << 30))


def activity_monitor_available():
    """Total less wired, app and compressed memory, from vm_stat."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    pages = {name: int(re.search(r"^{}:\s+(\d+)\.".format(re.escape(name)), out, re.M).group(1))
             for name in ("Pages wired down", "Anonymous pages", "Pages purgeable", "Pages occupied by compressor")}
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    return total - (pages["Pages wired down"] + pages["Anonymous pages"] - pages["Pages purgeable"]
                    + pages["Pages occupied by compressor"]) * page


@pytest.mark.parametrize("python", [[sys.executable], ["arch", "-x86_64", "/usr/bin/python3"]], ids=["native", "rosetta"])
def test_memory_read_by_sysctl_agrees_with_activity_monitor(python):
    probe = "import importlib.machinery as m, importlib.util as u; l = m.SourceFileLoader('h', {!r}); " \
            "h = u.module_from_spec(u.spec_from_loader('h', l)); l.exec_module(h); print(*h.memory())".format(str(HWGATE))
    env = {k: v for k, v in os.environ.items() if not k.startswith("HWGATE_")}
    before = activity_monitor_available()
    result = subprocess.run(python + ["-c", probe], capture_output=True, text=True, env=env)
    after = activity_monitor_available()
    if python[0] == "arch" and subprocess.run(python + ["-c", "pass"], capture_output=True).returncode:
        pytest.skip("no Rosetta Python here")
    assert result.returncode == 0, result.stderr
    total, available, compressible = map(int, result.stdout.split())
    assert total == int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    # Two slightly different definitions, read a moment apart on a busy machine.
    assert min(before, after) - (2 << 30) <= available <= max(before, after) + (2 << 30)
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    app = (int(re.search(r"^Anonymous pages:\s+(\d+)\.", out, re.M).group(1))
           - int(re.search(r"^Pages purgeable:\s+(\d+)\.", out, re.M).group(1))) * page
    compressor = int(re.search(r"^Pages occupied by compressor:\s+(\d+)\.", out, re.M).group(1)) * page
    assert abs(compressible - app - compressor) < 4 << 30


def test_memory_room_keeps_a_claim_reserved_when_its_job_frees_between_readings(monkeypatch):
    hw = load_hwgate()
    readings = iter([{7: 25 << 30}, {7: 0}])  # freed between the two footprint passes
    monkeypatch.setattr(hw, "footprints", lambda leases: next(readings))
    monkeypatch.setattr(hw, "memory", lambda: (64 << 30, 40 << 30, 64 << 30))
    available, allowance, unspent, ceiling = hw.memory_room([{"pgid": 7, "mem": 30 << 30}])
    assert (available, allowance, unspent, ceiling) == (40 << 30, 8 << 30, 30 << 30, (40 + 8 + 25) << 30)


def test_a_lease_caught_mid_rewrite_keeps_every_mem_job_waiting(monkeypatch, tmp_path):
    hw = load_hwgate()
    torn = tmp_path / "4242-torn.json"
    torn.write_text('{"cpus": 1, "slots": ["cpu"], "mem": 3')  # read while the job rewrites it in place
    monkeypatch.setattr(hw, "footprints", lambda leases: {})
    monkeypatch.setattr(hw, "memory", lambda: (64 << 30, 40 << 30, 64 << 30))
    room = hw.memory_room([hw.read_lease(str(torn))])
    available, allowance, unspent, _ = room
    assert unspent > available + allowance
    # Its claim is unknown, so even a claim beyond the whole machine waits instead of exiting 81.
    assert hw.never_fits(100 << 30, room) is None


def test_memory_room_reserves_a_whole_claim_for_a_job_not_yet_started(monkeypatch):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "footprints", lambda leases: {7: 25 << 30})
    monkeypatch.setattr(hw, "memory", lambda: (64 << 30, 40 << 30, 64 << 30))
    # Admitted a moment ago, so its lease names no group yet; an unrelated job uses 25 GiB.
    _, _, unspent, ceiling = hw.memory_room([{"mem": 30 << 30}, {"pgid": 7, "mem": 0, "within": None}])
    assert unspent == 30 << 30
    # It may already be allocating, so all it claimed counts as what its exit could free.
    assert ceiling == (40 + 8 + 25 + 30) << 30


def test_group_footprint_counts_every_process_in_the_group():
    hw = load_hwgate()
    job = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; b = bytearray(300 << 20);"
                            " subprocess.Popen([sys.executable, '-c', 'b = bytearray(200 << 20); import time;"
                            " time.sleep(30)']); print(flush=True); time.sleep(30)"],
                           start_new_session=True, stdout=subprocess.PIPE, text=True)
    try:
        job.stdout.readline()
        until = time.time() + 10
        while hw.group_footprint(job.pid) < 480 << 20 and time.time() < until:
            time.sleep(0.1)
        assert 480 << 20 <= hw.group_footprint(job.pid) < 700 << 20
    finally:
        os.killpg(job.pid, signal.SIGKILL)
        job.wait()


@pytest.mark.parametrize("memory, claim, rc", [
    ("64,40", "48G", 0), ("64,40", "48.5G", 81),  # 8 GiB allowance
    ("20,10", "14G", 0), ("20,10", "14.5G", 81),  # 20% of RAM caps it at 4 GiB
    ("64,2,1", "3G", 0), ("64,2,1", "3.5G", 81),  # only 1 GiB of app memory could be compressed; the rest is wired
])
def test_a_mem_job_starts_within_available_plus_allowance_and_is_refused_beyond(gate, memory, claim, rc):
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", claim, "--max-wait", "2", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY=memory)
    assert result.returncode == rc, result.stderr
    assert ("ran" in result.stdout) == (rc == 0)
    assert ("cannot fit" in result.stderr) == (rc == 81)


def test_a_mem_job_waits_for_a_running_jobs_claim_and_starts_once_it_exits(gate):
    holder = gate.background("run", "--needs", "cpu", "--cpus", "1", "--mem", "30G", "--", "sleep", "60",
                             HWGATE_FORCE_MEMORY="64,40")
    # The holder has allocated almost nothing yet, but its claim is still kept free for it.
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", "20G", "--max-wait", "2", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="64,40")
    assert result.returncode == 75, result.stderr
    assert "memory: needs 20.0 GiB, 18.0 GiB free for it" in result.stderr
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--cpus", "1", "--mem", "20G",
                               "--max-wait", "30", "--", "echo", "ran"], env=gate.environ(HWGATE_FORCE_MEMORY="64,40"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wait_for_status(gate, "memory: needs 20.0 GiB")
    holder.terminate()
    out, err = waiter.communicate(timeout=40)
    assert waiter.returncode == 0 and "ran" in out, err


@pytest.mark.parametrize("claim", [["--mem", "1G"], []], ids=["claimed", "unclaimed"])
def test_a_running_jobs_allocation_counts_against_its_claim_and_frees_on_exit(gate, claim):
    gate.background("run", "--needs", "cpu", "--cpus", "1", *claim, "--", sys.executable, "-c",
                    "import time; b = bytearray(b'x') * (600 << 20); time.sleep(60)", HWGATE_FORCE_MEMORY="64,10")
    wait_for_status(gate, "use 0.6 GiB", deadline=20)
    # 10 GiB available and 8 GiB of allowance fall short of 18.4 GiB; the running job's 0.6 GiB makes up the rest.
    result = gate("run", "--needs", "gpu", "--mem", "18.4G", "--max-wait", "2", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="64,10")
    assert result.returncode == 75, result.stderr
    assert "memory: needs 18.4 GiB" in result.stderr
    # Only the 0.4 GiB of its claim the job has not yet allocated stays reserved for it.
    result = gate("run", "--needs", "gpu", "--mem", "17.3G" if claim else "17.9G", "--max-wait", "2", "--", "echo",
                  "ran", HWGATE_FORCE_MEMORY="64,10")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr


def test_a_claim_that_stops_fitting_while_waiting_on_heat_is_refused(gate, tmp_path):
    reading = tmp_path / "memory"
    reading.write_text("64,40")
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "gpu", "--stable", "--mem", "45G",
                               "--max-wait", "30", "--", "echo", "ran"],
                              env=gate.environ(HWGATE_FORCE_MEMORY=reading, HWGATE_FORCE_THERMAL=1),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wait_for_status(gate, "thermal state is fair")  # waiting on heat, past its first memory check
    reading.write_text("64,10")  # something outside hwgate took the memory
    out, err = waiter.communicate(timeout=30)
    assert waiter.returncode == 81 and "cannot fit" in err, err


@pytest.mark.parametrize("scrub", [False, True], ids=["inherited-env", "scrubbed-env"])
def test_a_nested_jobs_allocation_counts_towards_its_parents_claim(gate, scrub):
    # Scrubbed, only the ledger knows the inner job runs inside the outer one.
    env = "{k: v for k, v in os.environ.items() if not k.startswith('HWGATE_HELD')}" if scrub else "os.environ"
    inner = ("import os, subprocess, sys; subprocess.run([sys.executable, {!r}, 'run', '--needs', 'gpu', '--',"
             " sys.executable, '-c', 'import time; b = bytearray(b\"x\") * (600 << 20); time.sleep(60)'], env={})"
             .format(str(HWGATE), env))
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--mem", "1G", "--", sys.executable, "-c", inner,
                    HWGATE_FORCE_MEMORY="64,10")
    wait_for_status(gate, "use 0.6 GiB", deadline=20)
    # The 0.6 GiB the nested job allocated is the parent's, so only 0.4 GiB of its claim stays reserved.
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", "17.3G", "--max-wait", "2", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="64,10")
    assert result.returncode == 0 and "ran" in result.stdout, result.stderr


def test_a_claim_that_could_never_fit_is_refused_while_stable_jobs_are_paused(gate):
    assert gate("pause-stable", "--reason", "test").returncode == 0
    result = gate("run", "--needs", "gpu", "--stable", "--mem", "500G", "--max-wait", "5", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="64,40")
    assert result.returncode == 81 and "cannot fit" in result.stderr, result.stderr


def test_a_claim_that_could_never_fit_is_refused_even_while_its_slot_is_full(gate):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "60")
    result = gate("run", "--needs", "gpu", "--mem", "500G", "--max-wait", "5", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="64,40")
    assert result.returncode == 81 and "cannot fit" in result.stderr, result.stderr


def test_status_keeps_a_memory_waiters_figures_current(gate, tmp_path):
    reading = tmp_path / "memory"
    reading.write_text("64,40")
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--mem", "30G", "--", "sleep", "60",
                    HWGATE_FORCE_MEMORY=reading)
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--cpus", "1", "--mem", "20G",
                               "--max-wait", "30", "--", "true"], env=gate.environ(HWGATE_FORCE_MEMORY=reading),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_status(gate, "needs 20.0 GiB, 18.0 GiB free for it")
        reading.write_text("64,41")  # same reason, new figures
        wait_for_status(gate, "needs 20.0 GiB, 19.0 GiB free for it")
    finally:
        waiter.kill()
        waiter.wait()


def test_an_earlier_mem_waiter_keeps_its_claim_free_from_later_mem_jobs_on_other_slots(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--mem", "30G", "--", "sleep", "60",
                    HWGATE_FORCE_MEMORY="64,40")
    waiter = subprocess.Popen([sys.executable, str(HWGATE), "run", "--needs", "cpu", "--cpus", "1", "--mem", "20G",
                               "--max-wait", "30", "--", "true"], env=gate.environ(HWGATE_FORCE_MEMORY="64,40", HWGATE_YIELD_LIMIT=0),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_status(gate, "memory: needs 20.0 GiB")
        # 10 GiB fits in the 18 GiB spare, but not beside the 20 GiB the earlier waiter claims.
        later = gate("run", "--needs", "gpu", "--mem", "10G", "--max-wait", "2", "--", "echo", "ran",
                     HWGATE_FORCE_MEMORY="64,40")
        assert later.returncode == 75, later.stderr
        assert "20.0 GiB claimed by --mem jobs waiting ahead" in later.stderr
        unclaimed = gate("run", "--needs", "gpu", "--max-wait", "2", "--", "echo", "ran", HWGATE_FORCE_MEMORY="64,40")
        assert unclaimed.returncode == 0 and "ran" in unclaimed.stdout, unclaimed.stderr
    finally:
        waiter.kill()
        waiter.wait()


@pytest.mark.parametrize("inner_needs, memory, scrub", [
    ("cpu", "64,40", False), ("gpu", "64,40", False), ("gpu", "unreadable", False), ("gpu", "64,40", True)],
    ids=["held-slot", "another-slot", "unreadable", "scrubbed-env"])
def test_a_mem_claim_inside_another_job_is_neither_checked_nor_counted(gate, inner_needs, memory, scrub):
    # The inner job reports status from inside its own run, so its lease is live while status reads it.
    # Scrubbed, only the ledger knows it runs inside the outer job, which launched it at once.
    env = "{k: v for k, v in os.environ.items() if not k.startswith('HWGATE_HELD')}" if scrub else "os.environ"
    inner = "import os, subprocess, sys; sys.exit(subprocess.run([sys.executable, {0!r}, 'run', '--needs', {1!r}," \
            " '--mem', '500G', '--', sys.executable, {0!r}, 'status'], env={2}).returncode)".format(
                str(HWGATE), inner_needs, env)
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--", sys.executable, "-c", inner, HWGATE_FORCE_MEMORY=memory)
    assert result.returncode == 0 and "budget:" in result.stdout, result.stderr
    assert "--mem is not checked for a job inside another gated job" in result.stderr
    assert "jobs claim 0.0 GiB" in result.stdout or memory == "unreadable"


def test_an_unreadable_memory_reading_keeps_a_mem_job_waiting(gate):
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", "1G", "--max-wait", "1", "--", "echo", "ran",
                  HWGATE_FORCE_MEMORY="unreadable")
    assert result.returncode == 75 and "ran" not in result.stdout, result.stderr
    assert "cannot read memory use" in result.stderr


def test_status_shows_memory_and_each_jobs_claim_and_use(gate):
    gate.background("run", "--needs", "cpu", "--cpus", "1", "--mem", "30G", "--", "sleep", "60",
                    HWGATE_FORCE_MEMORY="64,40")
    status = gate("status", HWGATE_FORCE_MEMORY="64,40").stdout
    assert "memory: 40.0 GiB of 64.0 GiB available, plus 8.0 GiB of swap allowance for --mem jobs; jobs claim 30.0 GiB" in status
    assert re.search(r"shares cpu, 1 cores, claims 30\.0 GiB, using \d+\.\d GiB", status), status


@pytest.mark.parametrize("command", [["next"], ["priority", "7"]], ids=["next", "priority"])
def test_the_user_can_move_a_waiting_job_to_the_front(gate, tmp_path, command):
    release, order = tmp_path / "release", tmp_path / "order"
    gate.background("run", "--needs", "gpu", "--stable", "--", "sh", "-c",
                    "while [ ! -f {} ]; do sleep 0.1; done".format(release), HWGATE_COOLDOWN=0)
    record = "echo {} >> " + str(order)
    earlier = queued_waiter(gate, "--needs", "gpu", "--max-wait", "30", "--", "sh", "-c", record.format("earlier"))
    later = queued_waiter(gate, "--needs", "gpu", "--max-wait", "30", "--", "sh", "-c", record.format("later") + "; sleep 1")
    try:
        moved = gate(command[0], str(later.pid), *command[1:])
        assert moved.returncode == 0, moved.stderr
        # At once, before either waiter has polled since.
        release.touch()
        assert earlier.wait(timeout=30) == 0 and later.wait(timeout=30) == 0
        assert order.read_text().split() == ["later", "earlier"]
    finally:
        for proc in (earlier, later):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_only_a_waiting_job_can_be_moved(gate):
    result = gate("next", "4242")
    assert result.returncode == 1 and "no job waiting to start has pid 4242" in result.stderr, result.stderr


def test_next_goes_above_a_priority_set_but_not_yet_published(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    (tmp_path / "priority").mkdir()
    queue = tmp_path / "queue"
    queue.mkdir()
    for pid in (1, 2):
        (queue / "{}-x.json".format(pid)).write_text(json.dumps({"pid": pid, "priority": 0, "since": pid}))
    monkeypatch.setattr(hw, "flock_nb", lambda fd: False)  # read as live waiters
    # `hwgate priority 1 5` ran a moment ago; waiter 1 has not polled since.
    (tmp_path / "priority" / "1").write_text("5")
    assert hw.cmd_priority(types.SimpleNamespace(action="next", pid=2, priority=None)) == 0
    assert (tmp_path / "priority" / "2").read_text() == "6"


CHARGER = {"ExternalConnected": True, "Voltage": 12500, "Amperage": 400,
           "AdapterDetails": {"Name": "140W USB-C Power Adapter", "Watts": 140},
           "PowerTelemetryData": {"SystemPowerIn": 27300, "SystemLoad": 22300}}
ON_BATTERY = {"ExternalConnected": False, "Voltage": 12000, "Amperage": (1 << 64) - 1500,
              "PowerTelemetryData": {"SystemPowerIn": 0, "SystemLoad": 17600}}


@pytest.mark.parametrize("reading, line", [
    (CHARGER, "power: 140W USB-C Power Adapter (140 W), drawing 27.3 W from it; system uses 22.3 W, battery charging at 5.0 W"),
    (ON_BATTERY, "power: on battery; system uses 17.6 W, battery draining 18.0 W"),
    (dict(CHARGER, AdapterDetails={"Description": "pd charger"}),
     "power: pd charger, drawing 27.3 W from it; system uses 22.3 W, battery charging at 5.0 W"),
    (None, None)], ids=["charger", "battery", "unnamed-charger", "no-telemetry"])
def test_status_reports_charger_and_system_watts(gate, reading, line):
    status = gate("status", HWGATE_FORCE_POWER=json.dumps(reading)).stdout
    if line:
        assert line + "\n" in status, status
    else:
        assert "power:" not in status, status


def test_a_running_backup_holds_back_only_backup_abort_jobs(gate):
    assert "time machine: backing up" in gate("status", HWGATE_FORCE_BACKUP=1).stdout
    assert gate("run", "--needs", "gpu", "--max-wait", "2", "--", "true", HWGATE_FORCE_BACKUP=1).returncode == 0
    held = gate("run", "--needs", "gpu", "--backup-abort", "--max-wait", "2", "--", "echo", "measured",
                HWGATE_FORCE_BACKUP=1)
    assert held.returncode == 75 and "Time Machine backup is running" in held.stderr, held.stderr
    assert "measured" not in held.stdout


def test_a_backup_starting_mid_run_aborts_a_backup_abort_job(gate, tmp_path):
    backup = tmp_path / "backup"
    backup.write_text("0")
    proc = gate.background("run", "--needs", "gpu", "--backup-abort", "--", "sleep", "60", HWGATE_FORCE_BACKUP=backup)
    time.sleep(2)
    backup.write_text("1")
    _, err = proc.communicate(timeout=20)
    assert proc.returncode == 76 and "Time Machine backup started" in err, err


def test_a_rerunnable_job_runs_again_once_the_backup_finishes(gate, tmp_path):
    backup, runs = tmp_path / "backup", tmp_path / "runs"
    backup.write_text("0")
    # The first run sleeps until the backup aborts it; the second finishes at once.
    script = "echo run >> {0}; [ $(wc -l < {0}) -gt 1 ] || sleep 60".format(runs)
    proc = gate.background("run", "--needs", "gpu", "--backup-abort", "--rerunnable", "--", "sh", "-c", script,
                           HWGATE_FORCE_BACKUP=backup)
    time.sleep(2)
    backup.write_text("1")
    time.sleep(8)
    assert runs.read_text().count("run") == 1, "reran while the backup was still running"
    backup.write_text("0")
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == 0, err
    assert runs.read_text().count("run") == 2 and "--rerunnable: running the job again" in err, err


def test_rerunnable_needs_backup_abort(gate):
    result = gate("run", "--needs", "gpu", "--rerunnable", "--", "true")
    assert result.returncode == 2 and "--rerunnable needs --backup-abort" in result.stderr, result.stderr


@pytest.mark.parametrize("reply, running", [
    (plistlib.dumps({"ClientID": "com.apple.backupd", "Running": True, "BackupPhase": "Copying"}), True),
    (plistlib.dumps({"ClientID": "com.apple.backupd", "Running": False, "Percent": -1}), False),
    (b"not a plist", False),
], ids=["running", "idle", "unreadable"])
def test_backups_are_read_from_tmutil(monkeypatch, reply, running):
    module = load_hwgate()
    monkeypatch.delenv("HWGATE_FORCE_BACKUP", raising=False)
    monkeypatch.setattr(module.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=reply))
    assert module.backup_running() is running


def test_a_stop_ends_a_rerunnable_job_waiting_out_the_backup(gate, tmp_path):
    backup = tmp_path / "backup"
    backup.write_text("0")
    proc = gate.background("run", "--needs", "gpu", "--backup-abort", "--rerunnable", "--max-wait", "1", "--",
                           "sleep", "60", HWGATE_FORCE_BACKUP=backup)
    time.sleep(2)
    backup.write_text("1")
    time.sleep(8)  # aborted, and now waiting past --max-wait for the backup to end
    assert proc.poll() is None
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == -signal.SIGTERM


def run_in_terminal(gate, *args, stop_after=None, columns=120, raw=False):
    """hwgate in a pseudo-terminal, with its output (escape codes stripped unless raw); SIGINT after stop_after seconds."""
    import fcntl, pty, select, struct, termios
    main, side = pty.openpty()
    fcntl.ioctl(side, termios.TIOCSWINSZ, struct.pack("HHHH", 40, columns, 0, 0))
    proc = subprocess.Popen([sys.executable, str(HWGATE), *args], env=gate.environ(), stdin=side, stdout=side,
                            stderr=side, close_fds=True)
    os.close(side)
    if stop_after:
        time.sleep(stop_after)
        proc.send_signal(signal.SIGINT)
    chunks = []
    deadline = time.time() + 20
    while time.time() < deadline:
        if not select.select([main], [], [], 1)[0]:
            continue
        try:
            chunk = os.read(main, 65536)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    os.close(main)
    if proc.poll() is None:
        proc.kill()
    rc = proc.wait(timeout=10)
    out = b"".join(chunks).decode()
    return rc, out if raw else re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out)


def test_a_terminal_gets_aligned_labels_bars_and_sections(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    wait_for_status(gate, "gpu: 1 of")
    rc, out = run_in_terminal(gate, "status")
    assert rc == 0
    assert "budget:    0/8 cores declared ░" in out, out
    assert "gpu:       1 of 6 jobs █░░░░░" in out, out
    assert "── slots" in out and "── jobs" in out, out


def test_live_status_redraws_until_interrupted_and_gives_the_terminal_back(gate):
    rc, out = run_in_terminal(gate, "status", "--live", "0.5", stop_after=3, raw=True)
    assert rc == 0, out
    assert out.count("hwgate status --live") >= 2, out
    assert out.rstrip().endswith("\x1b[?25h\x1b[?1049l"), repr(out[-80:])


def test_live_status_fits_a_narrow_terminal(gate):
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    wait_for_status(gate, "gpu: 1 of")
    rc, out = run_in_terminal(gate, "status", "--live", "0.5", stop_after=2, columns=40, raw=True)
    assert rc == 0, out
    # Each frame starts by clearing the screen, so its first line is not the end of the last frame's footer.
    out = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out.replace("\x1b[H\x1b[J", "\n")).replace("\r", "")
    assert max(len(line) for line in out.split("\n")) <= 40, out


def test_live_status_needs_a_terminal(gate):
    result = gate("status", "--live")
    assert result.returncode == 2 and "--live needs a terminal" in result.stderr, result.stderr


ALLOCATE = "import time; b = bytearray(400 << 20); b[::4096] = b'x' * len(b[::4096]); print('allocated', flush=True); time.sleep({})"


@pytest.mark.parametrize("claim, pressure, killed", [
    ("0.1G", "2", True),    # over its claim under pressure
    ("0.1G", "4", True),    # over its claim at critical pressure
    ("0.1G", "1", False),   # over its claim, but memory is plentiful
    ("2G", "4", False),     # within its claim, even at critical pressure
], ids=["underclaimed-under-pressure", "underclaimed-critical", "underclaimed-no-pressure", "within-claim"])
def test_a_job_over_its_claim_is_killed_only_under_memory_pressure(gate, claim, pressure, killed):
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", claim, "--", sys.executable, "-c", ALLOCATE.format(4),
                  HWGATE_FORCE_PRESSURE=pressure, HWGATE_FORCE_MEMORY="64,40")
    assert "allocated" in result.stdout, result.stderr
    if killed:
        assert result.returncode == 82 and "OOM: killed" in result.stderr and "claimed --mem 0.1 GiB" in result.stderr, result.stderr
    else:
        assert result.returncode == 0 and "OOM" not in result.stderr, result.stderr


def test_a_nested_jobs_memory_counts_against_the_outer_claim(gate):
    # The nested job takes the gpu slot, so it runs in a process group of its own.
    inner = [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--", sys.executable, "-c", ALLOCATE.format(30)]
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--mem", "0.1G", "--", *inner,
                  HWGATE_FORCE_PRESSURE="2", HWGATE_FORCE_MEMORY="64,40")
    assert result.returncode == 82 and "OOM: killed" in result.stderr, result.stderr


def pid_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_killed_job_takes_a_nested_job_that_ignores_sigterm_with_it(gate, tmp_path):
    pidfile = tmp_path / "inner.pid"
    stubborn = "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open({!r}, 'w').write(str(os.getpid())); time.sleep(60)".format(str(pidfile))
    # The inner wrapper forwards SIGTERM, but its job ignores it, so the outer grace runs out and SIGKILL takes the wrapper.
    inner = [sys.executable, str(HWGATE), "run", "--needs", "gpu", "--", sys.executable, "-c", stubborn]
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--timeout", "3", "--", *inner)
    assert result.returncode == 124, result.stderr
    pid = int(pidfile.read_text())
    for _ in range(50):
        if not pid_running(pid):
            break
        time.sleep(0.1)
    assert not pid_running(pid), "the nested job outlived its parent"



@pytest.mark.parametrize("total, killed", [("1", True), ("64", False)], ids=["over-a-quarter", "under-a-quarter"])
def test_a_job_without_mem_is_held_to_a_quarter_of_ram(gate, total, killed):
    # 400 MiB is over a quarter of a 1 GiB machine and well under a quarter of 64 GiB.
    result = gate("run", "--needs", "cpu", "--cpus", "1", "--", sys.executable, "-c", ALLOCATE.format(4),
                  HWGATE_FORCE_PRESSURE="2", HWGATE_FORCE_MEMORY="{},0.5".format(total))
    assert "allocated" in result.stdout, result.stderr
    if killed:
        assert result.returncode == 82 and "named no --mem, so its limit is 25% of RAM, 0.2 GiB" in result.stderr, result.stderr
    else:
        assert result.returncode == 0 and "OOM" not in result.stderr, result.stderr



def test_jobs_carry_their_agent_into_status_and_their_children(gate, tmp_path):
    seen = tmp_path / "seen"
    gate.background("run", "--needs", "gpu", "--agent", "alpha", "--", "sh", "-c", "echo $HWGATE_AGENT > {}; sleep 20".format(seen))
    gate.background("run", "--needs", "gpu", "--", "sleep", "20", HWGATE_AGENT="beta")
    status = wait_for_status(gate, "beta: 1 running")
    assert "alpha: 1 running, 0 waiting" in status, status
    assert "agent alpha" in status and "agent beta" in status, status
    assert seen.read_text().strip() == "alpha"



def test_each_job_is_recorded_in_history(gate):
    assert gate("run", "--needs", "cpu", "--cpus", "1", "--agent", "alpha", "--", "sh", "-c", "sleep 2.5; exit 3").returncode == 3
    entry = json.loads((gate.leases.parent / "history.jsonl").read_text().splitlines()[-1])
    assert entry["agent"] == "alpha" and entry["needs"] == ["cpu"] and entry["rc"] == 3, entry
    assert entry["ran"] >= 1 and entry["waited"] >= 0 and entry["ended_by"] is None, entry
    assert entry["peak"] is not None, entry  # sampled at least once in a 2.5s run
    nested = gate("run", "--needs", "cpu", "--agent", "outer", "--", sys.executable, str(HWGATE), "run", "--needs", "cpu",
                  "--agent", "inner", "--", "sh", "-c", "echo $HWGATE_AGENT")
    assert nested.stdout.strip() == "inner", nested.stderr
    # Started through a shell and asking for more cores than its parent holds, it is charged a lease of its own,
    # listed under its own name.
    status = "true; {} {} run --needs cpu --cpus 2 --agent inner -- {} {} status".format(
        sys.executable, HWGATE, sys.executable, HWGATE)  # two commands, so the shell stays a separate process
    extra = gate("run", "--needs", "cpu", "--cpus", "1", "--agent", "outer", "--", "sh", "-c", status)
    assert "inner: 1 running" in extra.stdout, extra.stdout
    # An empty --agent, as from an unset variable, falls back to HWGATE_AGENT.
    assert gate("run", "--needs", "cpu", "--agent", "", "--", "true", HWGATE_AGENT="envname").returncode == 0
    entry = json.loads((gate.leases.parent / "history.jsonl").read_text().splitlines()[-1])
    assert entry["agent"] == "envname", entry


def test_history_keeps_only_the_newest_records(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hw, "HISTORY_KEEP", 3)
    monkeypatch.setattr(hw, "HISTORY_TRIM_BYTES", 100)
    for i in range(10):
        hw.record_history({"n": i})
    kept = [json.loads(line)["n"] for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert kept == [7, 8, 9], kept


def test_history_records_a_priority_changed_while_waiting(gate):
    for _ in range(SEATS):
        gate.background("run", "--needs", "gpu", "--", "sleep", "3")
    waiter = queued_waiter(gate, "--needs", "gpu", "--max-wait", "20", "--", "echo", "marked")
    assert gate("priority", str(waiter.pid), "3").returncode == 0
    assert waiter.wait(timeout=30) == 0
    entries = [json.loads(line) for line in (gate.leases.parent / "history.jsonl").read_text().splitlines()]
    assert next(e for e in entries if e["cmd"] == "echo marked")["priority"] == 3, entries


def test_an_agents_jobs_run_as_one_group_placed_at_its_first(monkeypatch):
    hw = load_hwgate()
    queue, leases = [], []
    monkeypatch.setattr(hw, "read_queue", lambda: queue)
    monkeypatch.setattr(hw, "scan_leases", lambda reap=False: leases)

    def arrive(pid, agent):
        queue.append({"pid": pid, "agent": agent, "since": pid, "group": hw.join_group(agent, pid)})

    for pid, agent in enumerate("abaca", 1):
        arrive(pid, agent)
    assert [w["pid"] for w in hw.queue_order(queue)] == [1, 3, 5, 2, 4]
    assert hw.goes_first(queue[4], queue[1]) == \
        "pid 5 goes first: agent a queued its first job earlier, and its jobs run as a group"
    assert hw.goes_first(queue[0], queue[2]) == "pid 1 has waited longer and goes first"
    # The group keeps its place while only a running job is left of it; b's started job leaves b none.
    leases.append(dict(queue[0], started=6))
    queue[:] = [w for w in queue if w["pid"] == 4]
    arrive(7, "a")
    arrive(8, "b")
    assert [w["pid"] for w in hw.queue_order(queue)] == [7, 4, 8]
    # Jobs naming no agent are no group, and priority still comes first.
    arrive(9, "")
    arrive(10, "")
    assert [w["group"] for w in queue[-2:]] == [9, 10]
    assert hw.goes_first(dict(queue[-1], priority=1), queue[0]) == "pid 10 has priority 1 and goes first"


@pytest.mark.parametrize("locked, group", [(True, 40), (False, 50)])
def test_arrival_is_read_once_the_lock_is_held(monkeypatch, tmp_path, locked, group):
    """A job of the same agent registered at 40, while this one, started at 30, waited for the lock until 50."""
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    now, records = [30], []

    @contextlib.contextmanager
    def admit_lock():
        now[0] = 50
        yield locked

    class Registered(Exception):
        pass

    def queue_entry(record):
        records.append(dict(record))
        raise Registered

    monkeypatch.setattr(hw.time, "time", lambda: now[0])
    monkeypatch.setattr(hw, "admit_lock", admit_lock)
    monkeypatch.setattr(hw, "queue_entry", queue_entry)
    monkeypatch.setattr(hw, "read_queue", lambda: [{"agent": "a", "since": 40, "group": 40}])
    # A nested job's extra-core lease names the agent but no group: it is not where one began.
    monkeypatch.setattr(hw, "scan_leases", lambda reap=False: [{"agent": "a", "started": 35}])
    with pytest.raises(Registered):
        hw.acquire({"cpu"}, 0, set(), 0, False, queued={"agent": "a"})
    assert (records[0]["since"], records[0]["group"]) == (50, group)


def test_a_group_stops_taking_jobs_once_its_window_closes(monkeypatch):
    hw = load_hwgate()
    queue = [{"pid": 1, "agent": "a", "since": 1000, "group": 1000}]
    monkeypatch.setattr(hw, "read_queue", lambda: queue)
    monkeypatch.setattr(hw, "scan_leases", lambda reap=False: [])
    late = 1000 + hw.GROUP_WINDOW
    assert hw.join_group("a", late - 1) == 1000
    assert hw.join_group("a", late) == late
    # A group is never one that began after the job arrived, or jobs could wait on each other in a circle.
    assert hw.join_group("a", 999) == 999
    # The next job joins the group that is still open.
    queue.append({"pid": 2, "agent": "a", "since": late, "group": late})
    assert hw.join_group("a", late + 5) == late


def test_a_sharer_passes_an_earlier_stable_waiter_only_while_it_cannot_start(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    (tmp_path / "admit.lock").touch()
    monkeypatch.setattr(hw, "read_queue", lambda: [{"pid": 10, "stable": True, "needs": ["gpu"], "since": 1}])

    def admit(leases, priority=0, needs=("gpu",)):
        monkeypatch.setattr(hw, "scan_leases", lambda reap=False: leases)
        got = hw.try_admit(set(needs), 0, set(), False, {}, priority=priority, since=100)
        if got[3] is None:
            for fd in got[0].values():
                os.close(fd)
            os.close(got[1][0])
        return got[3]

    stable_cpu = {"path": "/x/1-a", "cpus": 4, "slots": ["cpu"], "shared": [], "mem": 0, "stable": True}
    sharer_cpu = dict(stable_cpu, stable=False, shared=["cpu"])
    # It could start now: the sharer waits its turn.
    assert admit([]) == "pid 10 has waited longer and goes first"
    assert admit([sharer_cpu]) == "pid 10 has waited longer and goes first"
    # Another --stable job is running, so it cannot: the sharer fills the idle gpu, unless of lower priority.
    assert admit([stable_cpu]) is None
    # Its slot is in use, so it waits only for that to empty: more sharers there would starve it.
    assert admit([dict(sharer_cpu, slots=["gpu"], shared=["gpu"])]) == "pid 10 has waited longer and goes first"
    # A waiter needing both slots, held up on the gpu, keeps later sharers off the cpu too, so they cannot
    # hand the blockage back and forth.
    monkeypatch.setattr(hw, "read_queue", lambda: [{"pid": 10, "stable": True, "needs": ["gpu", "cpu"], "since": 1}])
    assert admit([dict(sharer_cpu, slots=["gpu"], shared=["gpu"])], needs=("cpu",)) == "pid 10 has waited longer and goes first"
    assert admit([stable_cpu], priority=-1) == "pid 10 has priority 0 and goes first"


def test_an_earlier_sharer_holds_back_a_later_one_on_its_slot(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    (tmp_path / "admit.lock").touch()
    monkeypatch.setattr(hw, "read_queue", lambda: [{"pid": 10, "needs": ["cpu"], "since": 1}])
    assert hw.try_admit({"cpu"}, 0, set(), False, {}, since=100)[3] == "pid 10 has waited longer and goes first"


def test_waiting_stable_jobs_keep_only_their_largest_claim_free(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    (tmp_path / "admit.lock").touch()
    ahead = [{"pid": 10 + i, "stable": True, "needs": ["cpu"], "mem": gb << 30, "since": i}
             for i, gb in enumerate((10, 30, 20))]
    monkeypatch.setattr(hw, "read_queue", lambda: ahead)
    monkeypatch.setattr(hw, "memory_room", lambda leases: (40 << 30, 0, 0, 1 << 50))
    # 40 GiB free; --stable claims of 10, 30 and 20 GiB ahead run one at a time, so 30 is kept and 10 is left.
    fits = hw.try_admit({"gpu"}, 0, set(), False, {}, mem=10 << 30, since=100)
    assert fits[3] is None, fits[3]
    for fd in fits[0].values():
        os.close(fd)
    os.close(fits[1][0])
    refused = hw.try_admit({"gpu"}, 0, set(), False, {}, mem=11 << 30, since=100)
    assert refused[3] and "30.0 GiB claimed by --mem jobs waiting ahead" in refused[3], refused[3]


def test_only_one_job_runs_beside_a_stable_one(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    queue = []
    monkeypatch.setattr(hw, "read_queue", lambda: queue)

    def admit(leases, needs, stable=False, held=(), **kwargs):
        monkeypatch.setattr(hw, "scan_leases", lambda reap=False: leases)
        fds, lease, _, reason = hw.try_admit({needs} | set(held), 0, set(held), stable, {}, since=100, **kwargs)
        if reason is None:
            # Known before the job itself has started.
            record = hw.read_lease(lease[1])
            assert (record["stable"], record["within"]) == (stable, os.getpgrp() if held else None)
            for fd in [*fds.values(), lease[0]]:
                os.close(fd)
        return reason

    def lease(slot, **extra):
        return {"path": "/x/1-a", "cpus": 0, "slots": [slot], "shared": [slot], "mem": 0, **extra}

    for mine, other in (("gpu", "cpu"), ("cpu", "gpu")):
        bench, beside = lease(mine, shared=[], stable=True), lease(other)
        inside = lease(other, within=7)
        assert admit([bench], other) is None
        assert admit([bench, inside, lease(other, slots=[])], other) is None
        assert "at most 1 other job runs beside it" in admit([bench, beside], other)
        assert admit([bench, beside], other, override=True) is None
        # A nested job never waits: its parent may be what the others wait for.
        assert admit([bench, beside], other, held=(mine,)) is None
        # Starting, the --stable job waits until one is left.
        assert admit([beside, inside], mine, stable=True) is None
        assert "2 jobs are running on the other slot" in admit([beside, beside], mine, stable=True)
        assert admit([beside, beside], mine, stable=True, override=True) is None
        # Later jobs do not take the place of those it waits for, but fill the slot while its own is still in use.
        queue[:] = [{"pid": 10, "stable": True, "needs": [mine], "since": 1}]
        assert admit([], other) is None
        assert admit([beside], other) == "pid 10 has waited longer and goes first"
        assert admit([beside, lease(mine)], other) is None
        queue[0]["yields"] = "heat"
        assert admit([beside], other) is None
        queue.clear()


def test_a_lease_read_while_a_shorter_record_replaces_it_keeps_what_it_says(tmp_path):
    hw = load_hwgate()
    path = tmp_path / "1-a.json"
    path.write_text('{"cpus": 2, "slots": ["gpu"], "shared": [], "stable": true}"old": 1}')
    lease = hw.read_lease(str(path))
    assert lease["stable"] is True and lease["slots"] == ["gpu"]


def test_a_stable_job_starts_once_one_job_is_left_beside_it(gate):
    first = gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    gate.background("run", "--needs", "cpu", "--", "sleep", "20")
    wait_for_status(gate, "cpu: 2 of 6 jobs")
    bench = queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "30", "--", "sleep", "20", HWGATE_COOLDOWN=0,
                          HWGATE_STABLE_COOLDOWN=0)
    try:
        wait_for_status(gate, "2 jobs are running on the other slot")
        late = gate("run", "--needs", "cpu", "--max-wait", "0.5", "--", "true")
        assert late.returncode == 75 and "pid {} ".format(bench.pid) in late.stderr, late.stderr
        first.terminate()
        wait_for_status(gate, "gpu: busy")
        wait_for_status(gate, "cpu: 1 of 1 jobs")
        late = gate("run", "--needs", "cpu", "--max-wait", "0.5", "--", "true")
        assert late.returncode == 75 and "at most 1 other job runs beside it" in late.stderr, late.stderr
    finally:
        bench.terminate()
        bench.wait(timeout=20)


def test_an_agents_jobs_finish_together_end_to_end(gate, tmp_path):
    """a2 is queued after b1, and once a1, the only other job of a's, has already started."""
    order = tmp_path / "order"

    def job(agent, name, sleep=0):
        return ("--needs", "cpu", "--stable", "--agent", agent, "--max-wait", "60", "--", "sh", "-c",
                "echo {} >> {}; sleep {}".format(name, order, sleep))

    gate.background("run", "--needs", "cpu", "--stable", "--", "sleep", "4", HWGATE_COOLDOWN=0)
    procs = [queued_waiter(gate, *job("a", "a1", 5), HWGATE_COOLDOWN=0), queued_waiter(gate, *job("b", "b1"), HWGATE_COOLDOWN=0)]
    until = time.time() + 30
    while not order.exists():
        assert time.time() < until, "a1 never started"
        time.sleep(0.05)
    procs.append(queued_waiter(gate, *job("a", "a2"), HWGATE_COOLDOWN=0))
    for proc in procs:
        assert proc.wait(timeout=90) == 0
    assert order.read_text().split() == ["a1", "a2", "b1"], order.read_text()


@pytest.mark.parametrize("held, later, starts", [
    ({}, (), True),
    ({"HWGATE_YIELD_LIMIT": 0}, (), False),
    ({}, ("--stable",), False),
    ({}, ("--priority", "-1"), False),
], ids=["sharer", "past-the-limit", "stable", "lower-priority"])
def test_a_stable_job_cooling_down_lets_sharers_start(gate, held, later, starts):
    waiter = queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "30", "--", "true", HWGATE_FORCE_THERMAL=1, **held)
    try:
        wait_for_status(gate, "thermal state is fair")
        result = gate("run", "--needs", "gpu", *later, "--max-wait", "2", "--", "echo", "ran", HWGATE_STABLE_COOLDOWN=0)
        assert result.returncode == (0 if starts else 75), result.stderr
        assert starts or "pid {} ".format(waiter.pid) in result.stderr, result.stderr
    finally:
        waiter.kill()
        waiter.wait()


def test_a_job_waiting_out_a_backup_holds_nobody_back_until_it_ends(gate, tmp_path):
    backup = tmp_path / "backup"
    backup.write_text("1")
    # The gpu job keeps the waiter from starting once the backup has ended.
    gate.background("run", "--needs", "gpu", "--", "sleep", "20")
    waiter = queued_waiter(gate, "--needs", "gpu,cpu", "--stable", "--priority", "1", "--backup-abort", "--max-wait", "30",
                           "--", "true", HWGATE_FORCE_BACKUP=backup, HWGATE_STABLE_COOLDOWN=0)
    try:
        wait_for_status(gate, "a Time Machine backup is running")
        for kind in ((), ("--stable",)):
            result = gate("run", "--needs", "cpu", *kind, "--max-wait", "2", "--", "true", HWGATE_STABLE_COOLDOWN=0)
            assert result.returncode == 0, result.stderr
        backup.write_text("0")
        wait_for_status(gate, "gpu slot busy")
        result = gate("run", "--needs", "cpu", "--max-wait", "1", "--", "true")
        assert result.returncode == 75 and "pid {} has priority 1".format(waiter.pid) in result.stderr, result.stderr
    finally:
        waiter.kill()
        waiter.wait()


def test_the_cooldown_limit_counts_once_only_heat_is_left_and_binds_the_jobs_behind(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    now, queue, leases = [1000], [], [{"stable": True}]
    monkeypatch.setattr(hw.time, "time", lambda: now[0])
    monkeypatch.setattr(hw, "read_queue", lambda: queue)
    monkeypatch.setattr(hw, "scan_leases", lambda reap=False: leases)
    me = {"pid": 5, "since": 5, "stable": True}
    queue[:] = [me, {"pid": 6, "since": 6, "stable": True}, {"pid": 1, "since": 1},
                {"pid": 2, "since": 2, "stable": True, "yields": "backup"}]
    # While another --stable job runs, the limit has not started.
    assert hw.yields_to_heat(me, None) == (True, None)
    leases.clear()
    assert hw.yields_to_heat(me, None) == (True, 1000)
    now[0] += hw.YIELD_LIMIT
    assert hw.yields_to_heat(me, 1000) == (False, 1000)
    # Behind another --stable job, whatever slot it needs, it does as that one does.
    first = {"pid": 3, "since": 3, "stable": True, "needs": ["cpu"], "yields": "heat"}
    queue.append(first)
    assert hw.yields_to_heat(me, None) == (True, None)
    first["yields"] = None
    assert hw.yields_to_heat(me, None) == (False, None)


def test_a_waiter_that_yields_keeps_no_memory_from_the_jobs_it_lets_past(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    waiter = {"pid": 10, "stable": True, "needs": ["cpu"], "mem": 30 << 30, "since": 1}
    monkeypatch.setattr(hw, "read_queue", lambda: [waiter])
    monkeypatch.setattr(hw, "memory_room", lambda leases: (40 << 30, 0, 0, 1 << 50))
    refused = hw.try_admit({"gpu"}, 0, set(), False, {}, mem=20 << 30, since=100)
    assert "30.0 GiB claimed by --mem jobs waiting ahead" in refused[3], refused[3]
    waiter["yields"] = "heat"
    fds, lease, _, reason = hw.try_admit({"gpu"}, 0, set(), False, {}, mem=20 << 30, since=100)
    assert reason is None, reason
    for fd in [*fds.values(), lease[0]]:
        os.close(fd)
    waiter["yields"] = "backup"
    # It has seen the backup end, so the waiter's record is only out of date.
    assert "pid 10 has waited longer" in hw.try_admit({"cpu"}, 0, set(), True, {}, since=100, backup=True)[3]


def test_a_sharer_passes_one_kept_out_by_a_slot_it_does_not_need(monkeypatch, tmp_path):
    hw = load_hwgate()
    monkeypatch.setattr(hw, "STATE_DIR", str(tmp_path))
    for d in ("leases", "queue"):
        (tmp_path / d).mkdir()
    waiter = {"pid": 10, "needs": ["gpu", "cpu"], "since": 1, "mem": 30 << 30}
    queue = [waiter]
    monkeypatch.setattr(hw, "read_queue", lambda: queue)
    monkeypatch.setattr(hw, "memory_room", lambda leases: (40 << 30, 0, 0, 1 << 50))

    def starts(leases, stable=False, priority=0, mem=0):
        monkeypatch.setattr(hw, "scan_leases", lambda reap=False: leases)
        fds, lease, _, reason = hw.try_admit({"cpu"}, 0, set(), stable, {}, priority=priority, since=100, mem=mem << 30)
        for fd in [*fds.values(), lease[0]] if reason is None else ():
            os.close(fd)
        return reason is None

    def lease(slot, shared=True):
        return {"path": "/x/1-a", "cpus": 0, "slots": [slot], "shared": [slot] if shared else [], "mem": 0}

    held, sharer = [lease("gpu", shared=False)], lease("gpu")
    assert starts(held) and starts([sharer] * hw.SLOT_PARALLEL)
    # The waiter could start now, or its slot is the one this job needs too.
    assert not starts([]) and not starts([sharer])
    assert not starts([lease("cpu", shared=False)])
    # The last free seat stays the waiter's.
    assert starts(held + [lease("cpu")] * (hw.SLOT_PARALLEL - 2))
    assert not starts(held + [lease("cpu")] * (hw.SLOT_PARALLEL - 1))
    # One seat in all, however many wait for it.
    queue.append(dict(waiter, pid=11, mem=0))
    assert starts(held + [lease("cpu")] * (hw.SLOT_PARALLEL - 2))
    queue.pop()
    # Its memory claim is still kept free.
    assert starts(held, mem=10) and not starts(held, mem=11)
    # Nothing that would take the slot alone, or that the waiter outranks; and only a sharer is passed.
    assert not starts(held, stable=True) and not starts(held, priority=-1)
    waiter["stable"] = True
    assert not starts(held)


@pytest.mark.parametrize("limit, starts", [(300, True), (1, False)])
def test_a_job_waiting_for_memory_lets_smaller_ones_start(gate, limit, starts):
    memory = {"HWGATE_FORCE_MEMORY": "64,40"}
    gate.background("run", "--needs", "cpu", "--mem", "30G", "--", "sleep", "30", **memory)
    waiters = [queued_waiter(gate, "--needs", "gpu", "--mem", "20G", "--max-wait", "30", "--", "true",
                             HWGATE_YIELD_LIMIT=limit, **memory)]
    try:
        wait_for_status(gate, "memory: needs 20.0 GiB")
        # It cannot pass the first, and must not hold back what the first lets past.
        waiters.append(queued_waiter(gate, "--needs", "gpu", "--stable", "--max-wait", "30", "--", "true",
                                     HWGATE_STABLE_COOLDOWN=0, HWGATE_YIELD_LIMIT=limit, **memory))
        if not starts:
            time.sleep(5)  # past the limit, and the waiters have said so
        result = gate("run", "--needs", "gpu", "--mem", "5G", "--max-wait", "4", "--", "true", **memory)
        assert result.returncode == (0 if starts else 75), result.stderr
        assert starts or "goes first" in result.stderr, result.stderr
        assert all(waiter.poll() is None for waiter in waiters)
    finally:
        for waiter in waiters:
            waiter.kill()
            waiter.wait()
