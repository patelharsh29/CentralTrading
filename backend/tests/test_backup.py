"""Backup snapshots: consistent, pruned of caches, restorable into a working database."""

from __future__ import annotations

import sqlite3

from central_trading.ops.backup import CACHE_TABLES, snapshot


def test_snapshot_keeps_user_data_and_drops_caches(tmp_path):
    db = tmp_path / "app.db"
    con = sqlite3.connect(db)
    con.executescript("""
        create table users(id text primary key, email text);
        create table market_bars(symbol text, ts text, close real);
        create table ingestion_watermarks(symbol text, last text);
        create table model_runs(id text primary key, asset_class text, kind text, created_at text, result text);
        insert into users values ('u1', 'a@example.com');
        insert into market_bars values ('AAPL', '2026-01-01', 1.0);
        insert into ingestion_watermarks values ('AAPL', '2026-01-01');
        insert into model_runs values ('old', 'stocks', 'picks', '2026-01-01', '{}'),
                                      ('new', 'stocks', 'picks', '2026-01-02', '{}'),
                                      ('bs',  'stocks', 'build_state', '2026-01-02', '{}');
    """)
    con.commit()
    out = tmp_path / "snap.db"
    snapshot(db, out)
    snap = sqlite3.connect(out)
    assert snap.execute("select count(*) from users").fetchone()[0] == 1
    for t in ("market_bars", "ingestion_watermarks"):
        assert t in CACHE_TABLES and snap.execute(f"select count(*) from {t}").fetchone()[0] == 0
    assert [r[0] for r in snap.execute("select id from model_runs")] == ["new"]
    # The live database is untouched.
    assert con.execute("select count(*) from market_bars").fetchone()[0] == 1
