"""Create the always-free e2-micro server on Google Cloud (idempotent).

    python infra/gcp/provision.py

Needs the gcloud CLI, logged in (``gcloud auth login``), and an *open*
billing account: Google requires one even for free-tier resources. Every
resource here is chosen to stay inside the Always Free tier ($0):

* one e2-micro VM in us-east1, us-central1 or us-west1;
* a 30 GB *standard* persistent disk;
* an ephemeral external IP on the Standard network tier (a reserved static
  IP is billed whenever the VM is stopped; an ephemeral one is released);
* a Pub/Sub topic and subscription for budget updates (tiny, free tier).

Cost guard rails, in a dedicated project ``central-trading-<suffix>``:

* a budget of 0.01 (in the billing account's currency) that emails the billing admins when it's reached;
* the same budget publishes cost updates to Pub/Sub, and ``killswitch.py``
  (cron on the VM, every 5 minutes) unlinks billing from the project as soon
  as the month's net cost is above $0.00, which stops every paid resource.

The SSH key is generated locally (``~/.ssh/central_trading_gcp``). State goes
to ``.data/gcp_state.json``, which ``deploy.py`` reads.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
STATE = ROOT / ".data" / "gcp_state.json"
SSH_KEY = Path.home() / ".ssh" / "central_trading_gcp"
NAME = "central-trading"
REGION = os.environ.get("CT_GCP_REGION", "us-east1")  # closest free-tier region to Toronto
ZONE = f"{REGION}-b"
SA = "central-trading-vm"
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


def save(**kw) -> dict:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))
    return state


def project() -> str:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if state.get("project"):
        return state["project"]
    existing = gc("projects", "list", f"--filter=name:{NAME}", "--format=value(projectId)").split()
    pid = existing[0] if existing else f"{NAME}-{secrets.token_hex(3)}"
    if not existing:
        gc("projects", "create", pid, f"--name={NAME}")
    save(project=pid)
    return pid


def main() -> None:
    accounts = [a for a in gc("billing", "accounts", "list", "--filter=open=true",
                              "--format=value(name)").split() if a]
    if not accounts:
        sys.exit("No open billing account. Reopen one at https://console.cloud.google.com/billing "
                 "(the free tier is still $0; Google just requires an account on file).")
    account = accounts[0].split("/")[-1]
    pid = project()
    p = f"--project={pid}"
    print(f"project {pid}")
    if gc("billing", "projects", "describe", pid, "--format=value(billingEnabled)") != "True":
        gc("billing", "projects", "link", pid, f"--billing-account={account}")
    gc("services", "enable", "compute.googleapis.com", "pubsub.googleapis.com", "billingbudgets.googleapis.com",
       "cloudbilling.googleapis.com", p)

    # --- cost guard rails ------------------------------------------------------
    topic = f"projects/{pid}/topics/billing-alerts"
    if not gc("pubsub", "topics", "describe", "billing-alerts", p, "--format=value(name)", check=False):
        gc("pubsub", "topics", "create", "billing-alerts", p)
    if not gc("pubsub", "subscriptions", "describe", "billing-alerts-sub", p, "--format=value(name)", check=False):
        gc("pubsub", "subscriptions", "create", "billing-alerts-sub", p, "--topic=billing-alerts",
           "--message-retention-duration=1d")
    budgets = gc("billing", "budgets", "list", f"--billing-account={account}", f"--billing-project={pid}",
                 "--format=value(displayName)")
    if NAME not in budgets.split("\n"):
        currency = gc("billing", "accounts", "describe", account, "--format=value(currencyCode)") or "USD"
        gc("billing", "budgets", "create", f"--billing-account={account}", f"--billing-project={pid}",
           f"--display-name={NAME}", f"--budget-amount=0.01{currency}", f"--filter-projects=projects/{pid}",
           "--threshold-rule=percent=1.0", f"--notifications-rule-pubsub-topic={topic}")

    sa_email = f"{SA}@{pid}.iam.gserviceaccount.com"
    if not gc("iam", "service-accounts", "describe", sa_email, p, "--format=value(email)", check=False):
        gc("iam", "service-accounts", "create", SA, p, "--display-name=Central Trading VM (kill switch)")
        time.sleep(10)  # IAM propagation
    for role in ("roles/pubsub.subscriber", "roles/billing.projectManager"):
        gc("projects", "add-iam-policy-binding", pid, f"--member=serviceAccount:{sa_email}", f"--role={role}",
           "--condition=None", "--format=none")

    # --- network + VM --------------------------------------------------------------
    if not gc("compute", "firewall-rules", "describe", f"{NAME}-web", p, "--format=value(name)", check=False):
        gc("compute", "firewall-rules", "create", f"{NAME}-web", p, "--network=default",
           "--allow=tcp:80,tcp:443", "--target-tags=web", "--direction=INGRESS")
    if not gc("compute", "instances", "describe", NAME, p, f"--zone={ZONE}", "--format=value(name)", check=False):
        key_file = ROOT / ".data" / "gcp_ssh_keys"
        key_file.write_text(f"ubuntu:{ssh_public_key()}\n")
        gc("compute", "instances", "create", NAME, p, f"--zone={ZONE}", "--machine-type=e2-micro",
           "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud",
           "--boot-disk-size=30GB", "--boot-disk-type=pd-standard", "--network-tier=STANDARD", "--tags=web",
           f"--service-account={sa_email}", "--scopes=cloud-platform",
           "--metadata-from-file=" + ",".join([f"startup-script={HERE / 'startup.sh'}", f"ssh-keys={key_file}",
                                               f"killswitch={HERE / 'killswitch.py'}"]))
    ip = gc("compute", "instances", "describe", NAME, p, f"--zone={ZONE}",
            "--format=value(networkInterfaces[0].accessConfigs[0].natIP)")
    save(project=pid, zone=ZONE, ip=ip, ssh_key=str(SSH_KEY), billing_account=account)
    print(f"RUNNING at {ip}")


if __name__ == "__main__":
    main()
