"""Deploy (or update) Central Trading on the Oracle server. Safe to re-run.

    python infra/oracle/deploy.py

1. Waits for SSH and for the server's first-boot setup (cloud-init) to finish.
2. Copies the code with rsync (no .git, .env, local data, builds or iOS).
3. Writes the server's ``.env.prod``: the allowlisted keys from your local
   ``.env`` (market data, news, LLM; never broker, email or other personal
   settings), production flags, and secrets generated once and kept in
   ``.data/oracle_env_prod`` so redeploys keep sessions and the database password.
4. ``docker compose up -d --build`` on the server, then checks
   ``https://<ip>.sslip.io/api/health`` (Caddy fetches the certificate).
Prints the public URL.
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
STATE = ROOT / ".data" / "oracle_state.json"
PROD_ENV = ROOT / ".data" / "oracle_env_prod"
ALLOW = ["MARKET_DATA_PROVIDER", "ALPACA_BASE_URL", "ALPACA_API_KEY", "ALPACA_API_SECRET", "NEWS_PROVIDER",
         "ALPHA_VANTAGE_API_KEY", "LLM_PROVIDER", "ANTHROPIC_API_KEY"]
EXCLUDES = [".git", ".env", ".env.*", ".data", ".venv", "**/__pycache__", "**/node_modules", "engine/build",
            "web/dist", "ios", "docs/internal", "ProjectPlan.md", "**/.DS_Store", "infra/oracle/.env.prod"]


def sh(args: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, **kw)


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

        pw = secrets.token_urlsafe(24)
        stored = {"JWT_SECRET": secrets.token_urlsafe(48), "CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode(),
                  "POSTGRES_USER": "central", "POSTGRES_PASSWORD": pw, "POSTGRES_DB": "central_trading"}
        PROD_ENV.parent.mkdir(parents=True, exist_ok=True)
        PROD_ENV.write_text("\n".join(f"{k}={v}" for k, v in stored.items()) + "\n")
        PROD_ENV.chmod(0o600)
    local = dotenv(ROOT / ".env")
    url = f"https://{host}"
    values = {
        **{k: local[k] for k in ALLOW if local.get(k)},
        **stored,
        "DATABASE_URL": f"postgresql://{stored['POSTGRES_USER']}:{stored['POSTGRES_PASSWORD']}@db:5432/{stored['POSTGRES_DB']}",
        "ENVIRONMENT": "production", "PUBLIC_API_URL": url, "WEB_BASE_URL": url, "CORS_ORIGINS": url,
        # Paper-only public beta: built-in paper broker for everyone, no payments or bank links,
        # every paper feature free, and a global daily cap on paid AI calls.
        "BROKER_PROVIDER": "paper", "CRYPTO_BROKER_PROVIDER": "paper", "PAYMENT_PROVIDER": "mock",
        "BANKING_PROVIDER": "mock", "FLAG_OPEN_BETA": "true", "FLAG_PAID_SUBSCRIPTIONS": "false",
        "FLAG_BANK_LINKING": "false", "FLAG_LIVE_TRADING": "false", "LLM_DAILY_CALL_LIMIT": "300",
        "MODEL_REFRESH_IN_API": "false",
    }
    return "\n".join(f"{k}={v}" for k, v in values.items()) + "\n"


def main() -> None:
    if not STATE.exists():
        sys.exit("Run infra/oracle/provision.py first.")
    st = json.loads(STATE.read_text())
    ip, key = st["ip"], st["ssh_key"]
    host = f"{ip.replace('.', '-')}.sslip.io"
    target = f"ubuntu@{ip}"
    ssh = ["ssh", "-i", key, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10", target]

    for _ in range(60):  # SSH comes up a minute or two after RUNNING
        if subprocess.run([*ssh, "true"], capture_output=True).returncode == 0:
            break
        time.sleep(10)
    else:
        sys.exit("SSH never came up")
    print("waiting for first-boot setup (Docker install)...")
    sh([*ssh, "cloud-init status --wait >/dev/null; docker --version"])

    print("copying code...")
    sh(["rsync", "-az", "--delete", *[f"--exclude={e}" for e in EXCLUDES], "-e",
        f"ssh -i {key} -o StrictHostKeyChecking=accept-new", f"{ROOT}/", f"{target}:app/"])
    env = prod_env(host)
    sh([*ssh, "umask 077 && cat > app/infra/oracle/.env.prod"], input=env.encode())
    sh([*ssh, f"echo 'SITE_HOST={host}' > app/infra/oracle/.env"])

    print("building and starting (first build ~10 minutes on ARM)...")
    sh([*ssh, "cd app/infra/oracle && sg docker -c 'docker compose -f docker-compose.prod.yml up -d --build'"])

    url = f"https://{host}"
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=10) as r:
                if r.status == 200:
                    print(f"LIVE: {url}")
                    return
        except Exception:
            pass
        time.sleep(10)
    sys.exit(f"Started, but {url}/api/health isn't answering yet: check `docker compose logs` on the server.")


if __name__ == "__main__":
    main()
