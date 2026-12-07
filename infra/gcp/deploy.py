"""Deploy (or update) Central Trading on the Google Cloud e2-micro. Safe to re-run.

    python infra/gcp/deploy.py

1. Builds the single-container image for linux/amd64 on this machine
   (``infra/huggingface/Dockerfile``; skip with ``--no-build``) and streams it
   to the server with ``docker save | ssh docker load``: a 1 GB server can't
   build it comfortably.
2. Copies this folder's compose file, Caddyfile and backup script.
3. Writes the server's ``.env.prod``: allowlisted keys from the local ``.env``
   (market data, news, LLM; never broker, email or other personal settings),
   paper-only production flags, and secrets generated once and kept in
   ``.data/gcp_env_prod`` so redeploys keep everyone signed in.
4. ``docker compose up -d`` and waits for ``https://<ip>.sslip.io/api/health``.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
STATE = ROOT / ".data" / "gcp_state.json"
PROD_ENV = ROOT / ".data" / "gcp_env_prod"
IMAGE = "central-trading:gcp"
# BROKER_PROVIDER + MASTER_USER_EMAIL: the owner's account trades in the owner's
# Alpaca *paper* account (checked below); everyone else gets the built-in paper broker.
ALLOW = ["MARKET_DATA_PROVIDER", "ALPACA_BASE_URL", "ALPACA_API_KEY", "ALPACA_API_SECRET", "NEWS_PROVIDER",
         "ALPHA_VANTAGE_API_KEY", "LLM_PROVIDER", "ANTHROPIC_API_KEY", "BROKER_PROVIDER", "MASTER_USER_EMAIL"]


def dotenv(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def prod_env(host: str) -> str:
    stored = dotenv(PROD_ENV)
    if not stored:
        from cryptography.fernet import Fernet

        stored = {"JWT_SECRET": secrets.token_urlsafe(48), "CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode()}
        PROD_ENV.parent.mkdir(parents=True, exist_ok=True)
        PROD_ENV.write_text("\n".join(f"{k}={v}" for k, v in stored.items()) + "\n")
        PROD_ENV.chmod(0o600)
    local = dotenv(ROOT / ".env")
    if "paper" not in local.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"):
        sys.exit("ALPACA_BASE_URL isn't a paper-trading URL: refusing to deploy (this deployment is paper only).")
    url = f"https://{host}"
    values = {
        **{k: local[k] for k in ALLOW if local.get(k)},
        **stored,
        "PUBLIC_API_URL": url, "WEB_BASE_URL": url, "CORS_ORIGINS": url,
        "CRYPTO_BROKER_PROVIDER": local.get("BROKER_PROVIDER", "paper"),
        # 1 GB of RAM: fewer request threads (the DB pool must stay >= threads).
        "API_THREADS": "16", "DB_POOL_SIZE": "8", "DB_MAX_OVERFLOW": "8",
    }
    return "\n".join(f"{k}={v}" for k, v in values.items()) + "\n"


def main() -> None:
    if not STATE.exists():
        sys.exit("Run infra/gcp/provision.py first.")
    st = json.loads(STATE.read_text())
    ip, key = st["ip"], st["ssh_key"]
    host = f"{ip.replace('.', '-')}.sslip.io"
    target = f"ubuntu@{ip}"
    opts = ["-i", key, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10"]
    ssh = ["ssh", *opts, target]

    if "--no-build" not in sys.argv:
        print("building the image for linux/amd64...")
        subprocess.run(["docker", "buildx", "build", "--platform", "linux/amd64", "-f",
                        "infra/huggingface/Dockerfile", "-t", IMAGE, "--load", "."], cwd=ROOT, check=True)

    for _ in range(60):  # SSH comes up a minute after the VM starts
        if subprocess.run([*ssh, "true"], capture_output=True).returncode == 0:
            break
        time.sleep(10)
    else:
        sys.exit("SSH never came up")
    print("waiting for first-boot setup (Docker install)...")
    for _ in range(90):
        if subprocess.run([*ssh, "test -f /var/lib/central-trading-ready"], capture_output=True).returncode == 0:
            break
        time.sleep(10)
    else:
        sys.exit("startup script never finished: check `sudo journalctl -u google-startup-scripts`")

    print("uploading the image (docker save | docker load)...")
    save = subprocess.Popen(["docker", "save", IMAGE], stdout=subprocess.PIPE)
    subprocess.run([*ssh, "sg docker -c 'docker load'"], stdin=save.stdout, check=True)
    if save.wait() != 0:
        sys.exit("docker save failed")

    subprocess.run([*ssh, "mkdir -p app"], check=True)
    subprocess.run(["scp", *opts, str(HERE / "docker-compose.yml"), str(HERE / "Caddyfile"), str(HERE / "backup.sh"),
                    f"{target}:app/"], check=True)
    subprocess.run([*ssh, "umask 077 && cat > app/.env.prod"], input=prod_env(host).encode(), check=True)
    subprocess.run([*ssh, f"echo 'SITE_HOST={host}' > app/.env"], check=True)
    subprocess.run([*ssh, "cd app && sg docker -c 'docker compose up -d --remove-orphans && docker image prune -f'"],
                   check=True)

    url = f"https://{host}"
    for _ in range(60):
        try:
            # Generous timeout: right after a start the 1 GB server is swapping and
            # the first responses can take ~20 s.
            with urllib.request.urlopen(f"{url}/api/health", timeout=45) as r:
                if r.status == 200:
                    print(f"LIVE: {url}")
                    return
        except Exception:
            pass
        time.sleep(10)
    sys.exit(f"Started, but {url}/api/health isn't answering yet: check `docker compose logs` on the server.")


if __name__ == "__main__":
    main()
