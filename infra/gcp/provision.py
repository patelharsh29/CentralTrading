"""Create the always-free e2-micro server on Google Cloud (idempotent).

    python infra/gcp/provision.py

Needs the gcloud CLI, logged in (``gcloud auth login``), and an *open*
billing account: Google requires one even for free-tier resources, and
charges nothing while usage stays within the free tier:

* one e2-micro VM in us-east1, us-central1 or us-west1;
* a 30 GB standard persistent disk;
* its external IP address.

Creates, or reuses: a project ``central-trading-<suffix>`` linked to the
billing account, a firewall rule for HTTP/HTTPS, a static IP (so the
``<ip>.sslip.io`` address survives restarts), and the VM. The SSH key is
generated locally (``~/.ssh/central_trading_gcp``). State goes to
``.data/gcp_state.json``, which ``deploy.py`` reads.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".data" / "gcp_state.json"
SSH_KEY = Path.home() / ".ssh" / "central_trading_gcp"
NAME = "central-trading"
REGION = os.environ.get("CT_GCP_REGION", "us-east1")  # closest free-tier region to Toronto
ZONE = f"{REGION}-b"
GCLOUD = shutil.which("gcloud") or "/usr/local/share/google-cloud-sdk/bin/gcloud"


def gc(*args: str, check: bool = True) -> str:
    r = subprocess.run([GCLOUD, *args, "--quiet"], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"gcloud {' '.join(args[:3])} failed:\n{r.stderr.strip()}")
    return r.stdout.strip() if r.returncode == 0 else ""


def ssh_public_key() -> str:
    if not SSH_KEY.exists():
        SSH_KEY.parent.mkdir(mode=0o700, exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", NAME, "-f", str(SSH_KEY)], check=True,
                       capture_output=True)
    return SSH_KEY.with_suffix(".pub").read_text().strip()


def project() -> str:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if state.get("project"):
        return state["project"]
    existing = gc("projects", "list", f"--filter=name:{NAME}", "--format=value(projectId)").split()
    if existing:
        return existing[0]
    pid = f"{NAME}-{secrets.token_hex(3)}"
    gc("projects", "create", pid, f"--name={NAME}")
    return pid


def main() -> None:
    accounts = [a for a in gc("billing", "accounts", "list", "--filter=open=true",
                              "--format=value(name)").split() if a]
    if not accounts:
        sys.exit("No open billing account. Reopen one at https://console.cloud.google.com/billing "
                 "(the free tier is still $0; Google just requires an account on file).")
    pid = project()
    print(f"project {pid}")
    if gc("billing", "projects", "describe", pid, "--format=value(billingEnabled)") != "True":
        gc("billing", "projects", "link", pid, f"--billing-account={accounts[0].split('/')[-1]}")
    gc("services", "enable", "compute.googleapis.com", f"--project={pid}")

    p = f"--project={pid}"
    if not gc("compute", "firewall-rules", "describe", f"{NAME}-web", p, "--format=value(name)", check=False):
        gc("compute", "firewall-rules", "create", f"{NAME}-web", p, "--network=default",
           "--allow=tcp:80,tcp:443", "--target-tags=web", "--direction=INGRESS")
    if not gc("compute", "addresses", "describe", f"{NAME}-ip", p, f"--region={REGION}", "--format=value(name)",
              check=False):
        gc("compute", "addresses", "create", f"{NAME}-ip", p, f"--region={REGION}", "--network-tier=STANDARD")
    ip = gc("compute", "addresses", "describe", f"{NAME}-ip", p, f"--region={REGION}", "--format=value(address)")

    if not gc("compute", "instances", "describe", NAME, p, f"--zone={ZONE}", "--format=value(name)", check=False):
        key_file = ROOT / ".data" / "gcp_ssh_keys"
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(f"ubuntu:{ssh_public_key()}\n")
        gc("compute", "instances", "create", NAME, p, f"--zone={ZONE}", "--machine-type=e2-micro",
           "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud",
           "--boot-disk-size=30GB", "--boot-disk-type=pd-standard",
           f"--address={ip}", "--network-tier=STANDARD", "--tags=web",
           f"--metadata-from-file=startup-script={Path(__file__).parent / 'startup.sh'},ssh-keys={key_file}")
    STATE.write_text(json.dumps({"project": pid, "zone": ZONE, "ip": ip, "ssh_key": str(SSH_KEY)}, indent=1))
    print(f"RUNNING at {ip}")


if __name__ == "__main__":
    main()
