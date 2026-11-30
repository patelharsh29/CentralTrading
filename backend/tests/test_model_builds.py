"""Model builds belong to the worker: locking, cross-process state, no API training.

These pin the concurrency contract described in ``worker.py``:

* two threads that find the same stale run build it once (double-checked lock);
* the trading loop (``block=False``) never waits minutes for a build in progress;
* the build state is stored in the DB, so an API process sees the worker's build;
* with ``model_refresh_in_api`` off (production), reading a stale run starts nothing.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete

from central_trading.autotrader import service as svc_mod
from central_trading.autotrader.models import ModelRun
from central_trading.autotrader.service import ModelService
from central_trading.config import get_settings
from central_trading.db import session_scope

CLS = "crypto"


@pytest.fixture(autouse=True)
def _clean_runs():
    def wipe():
        with session_scope() as s:
            s.execute(delete(ModelRun).where(ModelRun.asset_class == CLS))
        svc_mod._LAST_ERROR.pop(CLS, None)
    wipe()
    yield
    wipe()


def _store_run(**result) -> ModelRun:
    with session_scope() as s:
        run = ModelRun(asset_class=CLS, kind="picks", result={"picks": [], **result})
        s.add(run)
        s.flush()
        s.expunge(run)
        return run


def _fake_build(calls: list, delay: float = 0.3):
    def build(self, asset_class, now=None):
        calls.append(threading.current_thread().name)
        time.sleep(delay)
        return {"picks": [], "model_used": "index"}, {"metrics": {}}
    return build


def test_concurrent_stale_checks_build_once(monkeypatch):
    calls: list = []
    monkeypatch.setattr(ModelService, "build", _fake_build(calls))
    ms = ModelService(get_settings())
    results = []
    threads = [threading.Thread(target=lambda: results.append(ms.ensure_fresh(CLS)), name=f"t{i}") for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 1  # the other three waited, re-checked, and found it fresh
    assert len({r.id for r in results}) == 1


def test_trading_loop_does_not_wait_for_a_running_build(monkeypatch):
    old = _store_run()
    with session_scope() as s:  # make it stale
        s.get(ModelRun, old.id).created_at = datetime.now(timezone.utc) - timedelta(days=3)
    gate = threading.Event()

    def slow_build(self, asset_class, now=None):
        gate.wait(10)
        return {"picks": []}, {}

    monkeypatch.setattr(ModelService, "build", slow_build)
    ms = ModelService(get_settings())
    builder = threading.Thread(target=ms.ensure_fresh, args=(CLS,))
    builder.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    got = ms.ensure_fresh(CLS, block=False)
    assert time.monotonic() - t0 < 1.0 and got.id == old.id  # the previous run, immediately
    assert ModelService.is_running(CLS)
    gate.set()
    builder.join(10)
    assert not ModelService.is_running(CLS)


def test_build_state_is_shared_through_the_database(monkeypatch):
    def boom(self, asset_class, now=None):
        raise RuntimeError("alpaca down")

    monkeypatch.setattr(ModelService, "build", boom)
    with pytest.raises(RuntimeError):
        ModelService(get_settings()).refresh(CLS)
    svc_mod._LAST_ERROR.pop(CLS, None)  # simulate a *different* process: no in-memory error
    assert ModelService.last_error(CLS) == "alpaca down"

    # A "running" row written by another process is visible, unless abandoned.
    svc_mod._set_build_state(CLS, "running")
    assert ModelService.is_running(CLS)
    with session_scope() as s:
        row = s.query(ModelRun).filter_by(asset_class=CLS, kind="build_state").one()
        row.result = {**row.result, "at": (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()}
    assert not ModelService.is_running(CLS)


def test_api_never_trains_in_production_mode(monkeypatch):
    started = []
    monkeypatch.setattr(ModelService, "refresh_in_background", lambda self, c: started.append(c) or True)
    ms = ModelService(get_settings().model_copy(update={"model_refresh_in_api": False}))
    body = ms.status(CLS)
    assert started == [] and body["picks"] == [] and "worker" in body["message"]
    assert ms.latest(CLS) is None and started == []
