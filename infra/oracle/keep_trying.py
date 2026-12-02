"""Keep trying to launch the Always Free ARM server until Oracle has capacity.

    python infra/oracle/keep_trying.py

Free A1 capacity has no queue: a launch succeeds only if a host happens to
have room at that moment (someone deleted a server, or Oracle added hardware),
so the only strategy is to ask often. This script sets up the network once,
then makes one launch call per attempt, rotating through the shapes.

Oracle rate-limits launch calls per tenant ("Too many requests", HTTP 429),
so the interval adapts: it starts at ``CT_RETRY_SECONDS`` (default 30), doubles
on a 429 up to 5 minutes, and drifts back down after attempts that aren't
throttled. Asking every second would only collect 429s.

Exits 0 once the server is RUNNING (state in ``.data/oracle_state.json``,
same as provision.py) and shows a macOS notification. Run at login by the
launchd agent that ``install_retry_agent.sh`` installs.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import oci

sys.path.insert(0, str(Path(__file__).parent))
import provision as p  # noqa: E402

BASE = float(os.environ.get("CT_RETRY_SECONDS", "30"))
MAX = 300.0
SHAPES = [(4, 24), (2, 12), (1, 6)]


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def notify(msg: str) -> None:
    subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "Central Trading"'],
                   capture_output=True)


def main() -> None:
    config = oci.config.from_file()
    compartment = config["tenancy"]
    compute = oci.core.ComputeClient(config)

    def existing():
        return [i for i in compute.list_instances(compartment, display_name=p.NAME).data
                if i.lifecycle_state not in ("TERMINATED", "TERMINATING")]

    inst = (existing() or [None])[0]
    if inst is None:
        subnet = p.network(config, compartment)
        image = p.ubuntu_image(compute, compartment)
        ads = [a.name for a in oci.identity.IdentityClient(config).list_availability_domains(compartment).data]
        user_data = base64.b64encode((Path(p.__file__).parent / "cloud-init.yaml").read_bytes()).decode()
        key = p.ssh_public_key()
        delay, n = BASE, 0
        log(f"retrying every ~{BASE:.0f}s across {len(ads)} availability domain(s)")
        while inst is None:
            ocpus, mem = SHAPES[n % len(SHAPES)]
            ad = ads[(n // len(SHAPES)) % len(ads)]
            n += 1
            try:
                inst = compute.launch_instance(oci.core.models.LaunchInstanceDetails(
                    compartment_id=compartment, availability_domain=ad, display_name=p.NAME,
                    shape="VM.Standard.A1.Flex",
                    shape_config=oci.core.models.LaunchInstanceShapeConfigDetails(ocpus=ocpus, memory_in_gbs=mem),
                    source_details=oci.core.models.InstanceSourceViaImageDetails(
                        image_id=image, boot_volume_size_in_gbs=100),
                    create_vnic_details=oci.core.models.CreateVnicDetails(subnet_id=subnet, assign_public_ip=True),
                    metadata={"ssh_authorized_keys": key, "user_data": user_data})).data
                log(f"attempt {n}: LAUNCHED {ocpus} OCPU / {mem} GB in {ad}")
            except oci.exceptions.ServiceError as exc:
                if exc.status == 429:
                    delay = min(MAX, delay * 2)
                else:
                    delay = max(BASE, delay * 0.8)
                log(f"attempt {n} {ocpus}/{mem}: {exc.status} {exc.message[:80]} (next in {delay:.0f}s)")
                time.sleep(delay)
            except Exception as exc:  # network blip, Mac waking from sleep: keep going
                log(f"attempt {n}: {type(exc).__name__}: {str(exc)[:80]}")
                time.sleep(60)
    else:
        log(f"instance already exists ({inst.lifecycle_state})")

    inst = p.wait(lambda: compute.get_instance(inst.id).data, lambda i: i.lifecycle_state == "RUNNING")
    ip = p.public_ip(config, compartment, inst.id)
    p.STATE.parent.mkdir(parents=True, exist_ok=True)
    p.STATE.write_text(json.dumps({"instance_id": inst.id, "ip": ip, "region": config["region"],
                                   "ssh_key": str(p.SSH_KEY)}, indent=1))
    log(f"RUNNING at {ip}")
    notify(f"Oracle server is RUNNING at {ip}. Next: python infra/oracle/deploy.py")


if __name__ == "__main__":
    main()
