"""SQLite backup and restore for single-container deployments (free Hugging Face Space).

A free Space has no persistent disk: every restart (a new deploy, or waking
from sleep) starts from the image. So the app's own data -- users, paper
accounts, strategies, orders, chats, equity history -- is copied every
``BACKUP_EVERY`` to a *private* Hugging Face dataset repo and restored on
startup. The trade-off, chosen deliberately for a free paper-trading beta:
a crash can lose up to one backup interval of activity.

What is backed up: everything except re-downloadable caches. Market bars,
news, sentiment scores and the asset list are dropped from the copy (they
refill from Alpaca on demand), and so are their ingestion watermarks --
restoring a watermark without its bars would make the app think it already
has data it doesn't. Only the newest model run per market/kind is kept.

How: SQLite's online backup API takes a consistent snapshot while the app
keeps writing (no locks held for long), the copy is pruned and VACUUMed, gzipped,
and uploaded with ``huggingface_hub``. To keep the dataset small, its git
history is squashed once a day (every upload would otherwise be kept forever).

    python -m central_trading.ops.backup restore   # at container start
    python -m central_trading.ops.backup loop      # background, every BACKUP_EVERY
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("central_trading.backup")
BACKUP_EVERY = int(os.environ.get("BACKUP_EVERY_SECONDS", "900"))
FILENAME = "central_trading.db.gz"
CACHE_TABLES = ("market_bars", "ingestion_watermarks", "news_articles", "article_scores", "article_tickers",
                "assets")


def _db_path() -> Path:
    from ..config import get_settings

    url = get_settings().database_url
    if not url.startswith("sqlite:///"):
        raise SystemExit("backup/restore only applies to SQLite deployments")
    return Path(url.removeprefix("sqlite:///"))


def _repo() -> tuple[str, str] | None:
    repo, token = os.environ.get("BACKUP_REPO"), os.environ.get("HF_TOKEN")
    return (repo, token) if repo and token else None


def snapshot(db: Path, out: Path) -> None:
    """Consistent, pruned copy of ``db`` at ``out`` (uncompressed)."""
    src = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(out)
    with dst:
        src.backup(dst)  # online backup: consistent even while the app writes
    src.close()
    tables = {r[0] for r in dst.execute("select name from sqlite_master where type='table'")}
    for t in CACHE_TABLES:
        if t in tables:
            dst.execute(f'DELETE FROM "{t}"')
    if "model_runs" in tables:
        dst.execute("""DELETE FROM model_runs WHERE kind = 'build_state' OR id NOT IN (
                         SELECT id FROM model_runs m WHERE created_at = (
                           SELECT max(created_at) FROM model_runs WHERE asset_class = m.asset_class AND kind = m.kind))""")
    dst.commit()
    dst.execute("VACUUM")
    dst.close()


def backup_once(last_digest: str | None = None) -> str | None:
    """Upload a snapshot if it changed since ``last_digest``. Returns the new digest."""
    target = _repo()
    if target is None:
        return last_digest
    repo, token = target
    db = _db_path()
    if not db.exists():
        return last_digest
    with tempfile.TemporaryDirectory() as tmp:
        raw, gz = Path(tmp) / "snap.db", Path(tmp) / FILENAME
        snapshot(db, raw)
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        if digest == last_digest:
            return digest
        with raw.open("rb") as f, gzip.open(gz, "wb", compresslevel=6) as g:
            shutil.copyfileobj(f, g)
        from huggingface_hub import HfApi

        HfApi(token=token).upload_file(path_or_fileobj=str(gz), path_in_repo=FILENAME, repo_id=repo,
                                       repo_type="dataset", commit_message=f"backup {datetime.now(timezone.utc):%Y-%m-%d %H:%M}Z")
        log.info("backed up %s (%.1f KB gzipped)", db.name, gz.stat().st_size / 1024)
        return digest


def restore() -> bool:
    """Download the latest backup into place if there is no local database yet."""
    target = _repo()
    db = _db_path()
    if target is None or db.exists():
        return False
    repo, token = target
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    try:
        path = hf_hub_download(repo, FILENAME, repo_type="dataset", token=token, force_download=True)
    except (EntryNotFoundError, RepositoryNotFoundError):
        log.info("no backup yet in %s: starting fresh", repo)
        return False
    db.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "rb") as g, db.open("wb") as f:
        shutil.copyfileobj(g, f)
    log.info("restored %s from %s", db, repo)
    return True


def loop() -> None:
    digest, last_squash = None, time.time()
    while True:
        time.sleep(BACKUP_EVERY)
        try:
            digest = backup_once(digest)
            if time.time() - last_squash > 86_400 and _repo():
                from huggingface_hub import HfApi

                repo, token = _repo()
                HfApi(token=token).super_squash_history(repo_id=repo, repo_type="dataset")
                last_squash = time.time()
        except Exception:  # a failed backup must never stop the next one
            log.exception("backup failed")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m central_trading.ops.backup")
    ap.add_argument("cmd", choices=["restore", "once", "loop"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "restore":
        restore()
    elif args.cmd == "once":
        backup_once()
    else:
        loop()


if __name__ == "__main__":
    main()
