"""Runners yield to a fleet reserved-memory window when its timer asks (``yield-request.json``)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from menagerie.pipeline import runner_job, tick

PT = ZoneInfo("America/Los_Angeles")
NOON = datetime(2026, 12, 3, 12, tzinfo=PT)  # a Thursday afternoon: the day policy, G off
NIGHT = datetime(2026, 12, 4, 22, 30, tzinfo=PT)  # Friday night Pacific: G's night


def request(start: datetime, hours: float = 4.5) -> str:
    """A request as the worker-window timer writes it (``tools/worker_windows.py``)."""

    def iso(at: datetime) -> str:
        return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return json.dumps({"schema": "fleet-yield-request/1", "window": "w-1", "holder": "st-torchlens-",
                       "release_by": iso(start), "window_end": iso(start + timedelta(hours=hours))},
                      indent=1)


@dataclass
class YieldOps:
    """Live runners on their spools; ``requests`` maps a job id to its yield-request.json text."""

    states: dict[str, str] = field(default_factory=lambda: {"a": "RUNNING", "b": "RUNNING"})
    spools: dict[str, str] = field(default_factory=lambda: {"a": "A", "b": "B"})
    sizes: dict[str, tuple[int, int]] = field(default_factory=lambda: {"a": (3, 20), "b": (6, 36)})
    requests: dict[str, str] = field(default_factory=dict)
    unreachable: bool = False
    refusal: str | None = None  # a submit refused with this reason
    busy: set[str] = field(default_factory=set)
    drained: dict[str, bool] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    submitted: list[runner_job.Runner] = field(default_factory=list)

    def yield_request(self, runner: runner_job.Runner, job: str) -> str | None:
        if self.unreachable:
            raise OSError("ssh worker: timed out")
        return self.requests.get(job)

    def job_state(self, job: str) -> str:
        return self.states.get(job, "MISSING")

    def allocation(self, job: str) -> tuple[int, int] | None:
        return self.sizes.get(job)

    def heartbeat_age(self, runner: runner_job.Runner) -> float | None:
        live = any(self.states[j] == "RUNNING" for j, n in self.spools.items() if n == runner.name)
        return 5.0 if live else None

    def discover(self, runner: runner_job.Runner) -> list[tuple[str, str | None]]:
        return [(j, None) for j, n in self.spools.items() if n == runner.name]

    def stopped(self, runner: runner_job.Runner) -> bool:
        return False

    def idle(self, runner: runner_job.Runner) -> bool:
        return runner.name not in self.busy

    def drain(self, runner: runner_job.Runner, on: bool) -> None:
        self.drained[runner.name] = on

    def requeue(self, runner: runner_job.Runner) -> None:
        raise AssertionError("a yield never requeues claims")

    def cancel(self, job: str) -> None:
        self.cancelled.append(job)
        self.states[job] = "INTERRUPTED"

    def submit(self, runner: runner_job.Runner, env: dict[str, str]) -> str:
        if self.refusal:
            raise runner_job.SubmitRefused(f"run-on submit for runner {runner.name}: {self.refusal}")
        self.submitted.append(runner)
        job = f"new-{runner.name}-{len(self.submitted)}"
        self.states[job], self.spools[job] = "RUNNING", runner.name
        self.sizes[job] = (runner.cpus, runner.memory_gib)
        return job


@pytest.fixture
def policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("MENAGERIE_WORK_ROOT", str(tmp_path))
    cfg = {"big_runner": True}
    monkeypatch.setattr(tick, "config", lambda: cfg)
    return cfg


def run(ops: YieldOps, state: dict[str, Any], now: datetime, **kw: Any) -> dict[str, dict[str, Any]]:
    result = runner_job.ensure(ops=ops, state=state, mode="full", demand={"2b": 0}, now=now, **kw)
    if not kw.get("dry_run"):
        state["runners"] = {**state.get("runners", {}), **{r["runner"]: r["record"] for r in result}}
    return {r["runner"]: r for r in result}


def adopted(ops: YieldOps, now: datetime = NOON) -> dict[str, Any]:
    """A state whose records name the live jobs (as after any earlier pass)."""

    state: dict[str, Any] = {}
    run(ops, state, now)
    return state


WINDOW = NOON + timedelta(hours=1, minutes=30)  # release_by: the window opens 90 minutes on


def test_a_request_holds_until_its_window_ends() -> None:
    text = request(WINDOW)
    assert runner_job.yield_ask(None, NOON) is None
    why = runner_job.yield_ask(text, NOON)
    assert why and "w-1" in why and "2026-12-03T21:30:00Z" in why  # yield by the window's start
    assert runner_job.yield_ask(text, WINDOW + timedelta(hours=4, minutes=29))
    assert runner_job.yield_ask(text, WINDOW + timedelta(hours=4, minutes=30)) is None  # over
    assert runner_job.yield_ask("{not json", NOON)  # unreadable: held (the fleet deletes it at the end)


def test_an_asked_busy_runner_drains_and_is_not_cancelled(policy: dict[str, Any]) -> None:
    ops = YieldOps(busy={"A"})
    state = adopted(ops)
    ops.requests["a"] = request(WINDOW)
    out = run(ops, state, NOON + timedelta(minutes=10))
    assert out["A"]["action"] == "held-yield" and "w-1" in out["A"]["detail"]
    assert ops.drained.get("A") is True and not ops.cancelled and not ops.submitted
    assert out["B"]["action"] == "ok"  # B was not asked: its usual pass
    assert runner_job.tries_declaration(out["A"], ops)[0] is None  # no new 2b lane while A yields
    out = run(ops, state, WINDOW + timedelta(minutes=5))  # release_by passed, claims still held
    assert out["A"]["action"] == "held-yield" and not ops.cancelled  # claimed work is never killed


def test_an_asked_idle_runner_is_cancelled_and_stays_off_while_the_request_holds(
        policy: dict[str, Any]) -> None:
    ops = YieldOps()
    state = adopted(ops)
    ops.requests["a"] = ops.requests["b"] = request(WINDOW)
    out = run(ops, state, NOON + timedelta(minutes=10))
    assert {out[n]["action"] for n in ("A", "B")} == {"yield"} and sorted(ops.cancelled) == ["a", "b"]
    for minutes in (20, 120, 300):
        out = run(ops, state, NOON + timedelta(minutes=minutes))
        assert out["A"]["action"] == out["B"]["action"] == "off"
    assert not ops.submitted


@pytest.mark.parametrize("over", ["cleared", "ended"])
def test_the_runners_return_after_the_window_and_a_yield_is_no_restart(
        policy: dict[str, Any], over: str) -> None:
    ops = YieldOps()
    state = adopted(ops)
    spent = [f"{NOON.date().isoformat()}T0{h}:00:00+00:00" for h in (1, 2, 3)]  # three restarts today
    for name in ("A", "B"):
        state["runners"][name]["restarts"] = spent
    ops.requests["a"] = ops.requests["b"] = request(WINDOW, hours=1)
    run(ops, state, NOON + timedelta(minutes=10))
    assert sorted(ops.cancelled) == ["a", "b"]
    if over == "cleared":  # the timer deleted the files when the window was released
        ops.requests.clear()
        later = NOON + timedelta(minutes=40)
    else:  # the files are still there but their window_end has passed
        later = WINDOW + timedelta(hours=1)
    out = run(ops, state, later)
    assert out["A"]["action"] == out["B"]["action"] == "restart"  # never "escalate"
    assert {r.name for r in ops.submitted} == {"A", "B"}
    assert all(state["runners"][n]["restarts"] == spent for n in ("A", "B"))
    assert not any(state["runners"][n].get("escalated_on") for n in ("A", "B"))


def test_a_start_refused_for_the_window_is_a_capacity_refusal(policy: dict[str, Any]) -> None:
    spent = [f"{NOON.date().isoformat()}T0{h}:00:00+00:00" for h in (1, 2, 3)]  # three restarts today
    ops = YieldOps(states={"a": "INTERRUPTED", "b": "FAILED"},
                   refusal="admission_timeout: Worker budget refused: " + runner_job.WINDOW_REFUSED)
    state = {"runners": {"A": {"job": "a", "restarts": spent, "cancelled": "a", "cancelled_for": "yield"},
                         "B": {"job": "b"}}}
    out = run(ops, state, NOON)  # A after its yield, B after a failure: both refused for the window
    assert out["A"]["action"] == out["B"]["action"] == "held-capacity"
    for name, restarts in (("A", spent), ("B", [])):  # nothing counted, nothing escalated
        record = runner_job.Record.from_mapping(state["runners"][name])
        assert runner_job.refused(record) and list(record.restarts) == restarts
        assert not record.escalated_on
    ops.refusal = None  # the window is over: the tick's refused-retry pass starts them
    out = run(ops, state, NOON + timedelta(minutes=5))
    assert out["A"]["action"] == out["B"]["action"] == "restart"
    assert state["runners"]["A"]["restarts"] == spent
    assert not runner_job.SubmitRefused("refused: Worker budget refused: other").capacity


def test_run_on_reads_a_window_refusal_as_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    run_on = runner_job.RunOn()
    reason = "NOT-STARTED: Worker budget refused: " + runner_job.WINDOW_REFUSED
    reading = json.dumps({"job": "j", "verdict": "refused", "reason": reason})
    monkeypatch.setattr(run_on, "_run", lambda argv, timeout=None: subprocess.CompletedProcess(
        argv, 6, reading, ""))
    assert run_on.job_state("j") == "REFUSED"
    reading = json.dumps({"job": "j", "verdict": "refused", "reason": "commit not on the remote"})
    monkeypatch.setattr(run_on, "_run", lambda argv, timeout=None: subprocess.CompletedProcess(
        argv, 6, reading, ""))
    assert run_on.job_state("j") == "REJECTED"  # a refusal for another reason still counts


def test_g_yields_at_night_when_asked(policy: dict[str, Any]) -> None:
    ops = YieldOps(states={"a": "RUNNING", "b": "RUNNING", "g": "RUNNING"},
                   spools={"a": "A", "b": "B", "g": "G"},
                   sizes={"a": (3, 20), "b": (3, 16), "g": (6, 40)})
    state = adopted(ops, NIGHT)
    ops.requests["g"] = request(NIGHT + timedelta(hours=1))
    out = run(ops, state, NIGHT + timedelta(minutes=10))
    assert out["G"]["action"] == "yield" and ops.cancelled == ["g"]
    assert out["A"]["action"] == out["B"]["action"] == "ok"
    out = run(ops, state, NIGHT + timedelta(minutes=20))
    assert out["G"]["action"] == "off" and not ops.submitted  # G is not started again


def test_the_yield_holds_without_the_big_runner_too(policy: dict[str, Any]) -> None:
    policy["big_runner"] = False
    ops = YieldOps(busy={"B"})
    state = adopted(ops)
    ops.requests["a"] = ops.requests["b"] = request(WINDOW)
    out = run(ops, state, NOON + timedelta(minutes=10))
    assert out["A"]["action"] == "yield" and out["B"]["action"] == "held-yield"
    assert ops.cancelled == ["a"] and ops.drained == {"B": True} and not ops.submitted


def test_an_unread_request_leaves_the_usual_pass(policy: dict[str, Any]) -> None:
    ops = YieldOps()
    state = adopted(ops)
    ops.requests["a"], ops.unreachable = request(WINDOW), True
    out = run(ops, state, NOON + timedelta(minutes=10))
    assert out["A"]["action"] == "ok" and not ops.cancelled


def test_a_dry_run_changes_nothing(policy: dict[str, Any]) -> None:
    ops = YieldOps(busy={"B"})
    state = adopted(ops)
    ops.requests["a"] = ops.requests["b"] = request(WINDOW)
    out = run(ops, state, NOON + timedelta(minutes=10), dry_run=True)
    assert out["A"]["action"] == "yield" and out["B"]["action"] == "held-yield"
    assert not ops.cancelled and not ops.drained and not ops.submitted


def test_run_on_reads_the_request_from_the_jobs_run_on_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    run_on, scripts = runner_job.RunOn(), []
    monkeypatch.setattr(run_on, "_stat", lambda runner, script: scripts.append(script) or "{}")
    a = runner_job.DEFAULT_RUNNERS[1]
    assert run_on.yield_request(a, "menagerie-20261205t050000z-abc") == "{}"
    assert ".orca-run/jobs/menagerie-20261205t050000z-abc/yield-request.json" in scripts[0]
    assert run_on.yield_request(a, "../x") is None and len(scripts) == 1  # never asked for a bad id
