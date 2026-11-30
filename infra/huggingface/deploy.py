"""Deploy Central Trading to a free Hugging Face Space (one command, idempotent).

    HF_TOKEN=hf_... python infra/huggingface/deploy.py        # or put HF_TOKEN in .env

What it does:
1. Creates (if needed) a public Docker Space ``<user>/central-trading`` and a
   *private* dataset ``<user>/central-trading-backups`` for database backups.
2. Sets the Space's secrets from an allowlist of ``.env`` keys (market data,
   news and LLM keys only; never broker, email or other personal settings),
   plus app secrets generated once and kept in ``.data/hf_deploy_secrets.json``
   so redeploys don't log everyone out.
3. Uploads only what the image needs (backend, engine, web, this folder) with
   the Space's own README header and Dockerfile at the root.
4. Waits until the Space is running and prints its URL.

Every value is read from the environment or files; nothing secret is printed.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, SpaceStage

ROOT = Path(__file__).resolve().parents[2]
SPACE_NAME = os.environ.get("HF_SPACE_NAME", "central-trading")
SECRET_KEYS = ["MARKET_DATA_PROVIDER", "ALPACA_BASE_URL", "ALPACA_API_KEY", "ALPACA_API_SECRET", "NEWS_PROVIDER",
               "ALPHA_VANTAGE_API_KEY", "LLM_PROVIDER", "ANTHROPIC_API_KEY"]
GENERATED = ROOT / ".data" / "hf_deploy_secrets.json"
UPLOAD = ["backend/pyproject.toml", "backend/central_trading/**", "engine/**", "web/**", "infra/huggingface/**"]
IGNORE = ["**/__pycache__/**", "**/*.pyc", "engine/build/**", "web/node_modules/**", "web/dist/**",
          "web/tsconfig.tsbuildinfo", "**/.DS_Store"]

SPACE_README = """---
title: Central Trading
emoji: 📈
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Paper-trading platform with ML auto-traders and research
---

Paper-trading beta of [Central Trading](https://github.com/patelharsh29/CentralTrading): AI auto-traders for stocks and
crypto, plain-English practice strategies, live portfolio, options research. **Paper money only.**
"""


def dotenv() -> dict[str, str]:
    out = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def generated_secrets() -> dict[str, str]:
    if GENERATED.exists():
        return json.loads(GENERATED.read_text())
    from cryptography.fernet import Fernet

    values = {"JWT_SECRET": secrets.token_urlsafe(48), "CREDENTIAL_ENCRYPTION_KEY": Fernet.generate_key().decode()}
    GENERATED.parent.mkdir(parents=True, exist_ok=True)
    GENERATED.write_text(json.dumps(values))
    GENERATED.chmod(0o600)
    return values


def main() -> None:
    env = dotenv()
    token = os.environ.get("HF_TOKEN") or env.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN (a Hugging Face *write* token) in .env or the environment.")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space, backups = f"{user}/{SPACE_NAME}", f"{user}/{SPACE_NAME}-backups"
    host = f"{user}-{SPACE_NAME}".lower().replace("_", "-").replace(".", "-")
    url = f"https://{host}.hf.space"

    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    api.create_repo(backups, repo_type="dataset", exist_ok=True, private=True)
    print(f"space {space}, private backups {backups}")

    for k in SECRET_KEYS:
        if env.get(k):
            api.add_space_secret(space, k, env[k])
    for k, v in generated_secrets().items():
        api.add_space_secret(space, k, v)
    api.add_space_secret(space, "HF_TOKEN", token)  # lets the backup loop write to the private dataset
    for k, v in {"BACKUP_REPO": backups, "PUBLIC_API_URL": url, "WEB_BASE_URL": url, "CORS_ORIGINS": url}.items():
        api.add_space_variable(space, k, v)
    print("secrets and variables set")

    api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md", repo_id=space,
                    repo_type="space", commit_message="Space header")
    api.upload_file(path_or_fileobj=str(ROOT / "infra/huggingface/Dockerfile"), path_in_repo="Dockerfile",
                    repo_id=space, repo_type="space", commit_message="Dockerfile")
    api.upload_folder(folder_path=str(ROOT), repo_id=space, repo_type="space", allow_patterns=UPLOAD,
                      ignore_patterns=IGNORE, commit_message="Deploy Central Trading")
    print("code uploaded; building (first build takes ~5-10 minutes)")

    t0 = time.time()
    while time.time() - t0 < 1800:
        stage = api.get_space_runtime(space).stage
        if stage == SpaceStage.RUNNING:
            print(f"RUNNING: {url}")
            return
        if stage in (SpaceStage.BUILD_ERROR, SpaceStage.RUNTIME_ERROR, SpaceStage.CONFIG_ERROR):
            sys.exit(f"Space failed: {stage}. See the logs at https://huggingface.co/spaces/{space}")
        time.sleep(20)
    sys.exit("Timed out waiting for the Space; check its page for progress.")


if __name__ == "__main__":
    main()
