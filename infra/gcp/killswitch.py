#!/usr/bin/env python3
"""Billing kill switch, run by cron on the server every 5 minutes.

The project's budget (provision.py) publishes cost updates to a Pub/Sub
topic several times a day. This script pulls them and, if the project's
cost for the month is above ``LIMIT`` dollars, unlinks the billing account
from the project. Google then stops every paid resource in it (including
this server), so nothing can keep charging.

Standard library only, authenticated as the VM's service account through
the metadata server: no SDK, no Cloud Function (which would itself need
Cloud Build, Artifact Registry and Cloud Storage).
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.request
from datetime import datetime, timezone

LIMIT = 0.0  # dollars: any net cost at all after free-tier credits
SUBSCRIPTION = "billing-alerts-sub"
META = "http://metadata.google.internal/computeMetadata/v1"


def meta(path: str) -> str:
    req = urllib.request.Request(f"{META}/{path}", headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode()


def call(method: str, url: str, token: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url, method=method, data=json.dumps(body or {}).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ} {msg}", flush=True)


def main() -> None:
    project = meta("project/project-id")
    token = json.loads(meta("instance/service-accounts/default/token"))["access_token"]
    sub = f"https://pubsub.googleapis.com/v1/projects/{project}/subscriptions/{SUBSCRIPTION}"
    msgs = call("POST", f"{sub}:pull", token, {"maxMessages": 50}).get("receivedMessages", [])
    if not msgs:
        return
    worst = 0.0
    for m in msgs:
        data = json.loads(base64.b64decode(m["message"].get("data", "")) or b"{}")
        worst = max(worst, float(data.get("costAmount", 0)))
    call("POST", f"{sub}:acknowledge", token, {"ackIds": [m["ackId"] for m in msgs]})
    log(f"{len(msgs)} budget update(s); month-to-date cost ${worst:.4f}")
    if worst > LIMIT:
        log(f"cost ${worst:.4f} > ${LIMIT:.2f}: DISABLING BILLING for {project}")
        call("PUT", f"https://cloudbilling.googleapis.com/v1/projects/{project}/billingInfo", token,
             {"billingAccountName": ""})
        log("billing disabled; Google will now stop the project's resources")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # cron will try again in 5 minutes
        log(f"error: {exc}")
        sys.exit(1)
