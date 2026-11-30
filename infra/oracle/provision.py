"""Create the Always Free server on Oracle Cloud (idempotent).

    python infra/oracle/provision.py

Needs ``~/.oci/config`` with an API key (Console -> My profile -> API keys).
Creates, or reuses by name, in the tenancy's root compartment:

* a VCN with an internet gateway, a default route, and a security list that
  admits only SSH (22), HTTP (80) and HTTPS (443);
* a public subnet;
* an ARM ``VM.Standard.A1.Flex`` instance on Ubuntu 24.04: 4 OCPUs and 24 GB,
  the whole Always Free allowance, with a 100 GB boot volume.

Free A1 capacity is often exhausted ("Out of host capacity"): every
availability domain is tried, then smaller shapes (2 OCPU / 12 GB). The SSH
key is generated locally (``~/.ssh/central_trading_oci``) and never leaves
this machine except as its public half. State goes to
``.data/oracle_state.json``, which ``deploy.py`` reads.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import oci

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".data" / "oracle_state.json"
SSH_KEY = Path.home() / ".ssh" / "central_trading_oci"
NAME = "central-trading"
SHAPES = [(4, 24), (2, 12), (1, 6)]  # (OCPUs, GB): try the full free allowance first
# ``CT_SHAPE=<index>`` tries only that shape: a retry loop that rotates one
# attempt per run stays under Oracle's per-tenant launch rate limit.
if os.environ.get("CT_SHAPE"):
    SHAPES = [SHAPES[int(os.environ["CT_SHAPE"]) % len(SHAPES)]]


def ssh_public_key() -> str:
    if not SSH_KEY.exists():
        SSH_KEY.parent.mkdir(mode=0o700, exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", NAME, "-f", str(SSH_KEY)], check=True,
                       capture_output=True)
    return SSH_KEY.with_suffix(".pub").read_text().strip()


def wait(fn, ok, every=5, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = fn()
        if ok(r):
            return r
        time.sleep(every)
    raise TimeoutError("timed out waiting for Oracle Cloud")


def network(config: dict, compartment: str) -> str:
    vn = oci.core.VirtualNetworkClient(config)
    vcns = [v for v in vn.list_vcns(compartment).data if v.display_name == f"{NAME}-vcn"]
    vcn = vcns[0] if vcns else vn.create_vcn(oci.core.models.CreateVcnDetails(
        compartment_id=compartment, cidr_blocks=["10.0.0.0/16"], display_name=f"{NAME}-vcn",
        dns_label="ctvcn")).data
    vcn = wait(lambda: vn.get_vcn(vcn.id).data, lambda v: v.lifecycle_state == "AVAILABLE")

    igws = vn.list_internet_gateways(compartment, vcn_id=vcn.id).data
    igw = igws[0] if igws else vn.create_internet_gateway(oci.core.models.CreateInternetGatewayDetails(
        compartment_id=compartment, vcn_id=vcn.id, is_enabled=True, display_name=f"{NAME}-igw")).data
    vn.update_route_table(vcn.default_route_table_id, oci.core.models.UpdateRouteTableDetails(route_rules=[
        oci.core.models.RouteRule(destination="0.0.0.0/0", destination_type="CIDR_BLOCK",
                                  network_entity_id=igw.id)]))

    def tcp(port: int):
        return oci.core.models.IngressSecurityRule(
            protocol="6", source="0.0.0.0/0",
            tcp_options=oci.core.models.TcpOptions(destination_port_range=oci.core.models.PortRange(min=port, max=port)))

    vn.update_security_list(vcn.default_security_list_id, oci.core.models.UpdateSecurityListDetails(
        ingress_security_rules=[tcp(22), tcp(80), tcp(443),
                                # ICMP "fragmentation needed": path-MTU discovery, without
                                # which large HTTPS responses can stall on some networks.
                                oci.core.models.IngressSecurityRule(
                                    protocol="1", source="0.0.0.0/0",
                                    icmp_options=oci.core.models.IcmpOptions(type=3, code=4))],
        egress_security_rules=[oci.core.models.EgressSecurityRule(destination="0.0.0.0/0", protocol="all")]))

    subnets = [s for s in vn.list_subnets(compartment, vcn_id=vcn.id).data if s.display_name == f"{NAME}-subnet"]
    subnet = subnets[0] if subnets else vn.create_subnet(oci.core.models.CreateSubnetDetails(
        compartment_id=compartment, vcn_id=vcn.id, cidr_block="10.0.0.0/24", display_name=f"{NAME}-subnet",
        dns_label="ctsub", security_list_ids=[vcn.default_security_list_id],
        route_table_id=vcn.default_route_table_id)).data
    wait(lambda: vn.get_subnet(subnet.id).data, lambda s: s.lifecycle_state == "AVAILABLE")
    return subnet.id


def ubuntu_image(compute, compartment: str) -> str:
    images = compute.list_images(compartment, operating_system="Canonical Ubuntu", operating_system_version="24.04",
                                 shape="VM.Standard.A1.Flex", sort_by="TIMECREATED", sort_order="DESC").data
    if not images:
        sys.exit("No Ubuntu 24.04 ARM image found in this region")
    return images[0].id


def public_ip(config: dict, compartment: str, instance_id: str) -> str:
    compute, vn = oci.core.ComputeClient(config), oci.core.VirtualNetworkClient(config)
    att = wait(lambda: compute.list_vnic_attachments(compartment, instance_id=instance_id).data, lambda a: bool(a))
    return vn.get_vnic(att[0].vnic_id).data.public_ip


def main() -> None:
    config = oci.config.from_file()
    compartment = config["tenancy"]
    compute = oci.core.ComputeClient(config)
    existing = [i for i in compute.list_instances(compartment, display_name=NAME).data
                if i.lifecycle_state not in ("TERMINATED", "TERMINATING")]
    if existing:
        inst = existing[0]
        print(f"instance exists ({inst.lifecycle_state})")
    else:
        subnet = network(config, compartment)
        image = ubuntu_image(compute, compartment)
        ads = [a.name for a in oci.identity.IdentityClient(config).list_availability_domains(compartment).data]
        user_data = base64.b64encode((Path(__file__).parent / "cloud-init.yaml").read_bytes()).decode()
        inst, last_error = None, None
        for ocpus, mem in SHAPES:
            for ad in ads:
                try:
                    inst = compute.launch_instance(oci.core.models.LaunchInstanceDetails(
                        compartment_id=compartment, availability_domain=ad, display_name=NAME,
                        shape="VM.Standard.A1.Flex",
                        shape_config=oci.core.models.LaunchInstanceShapeConfigDetails(ocpus=ocpus, memory_in_gbs=mem),
                        source_details=oci.core.models.InstanceSourceViaImageDetails(
                            image_id=image, boot_volume_size_in_gbs=100),
                        create_vnic_details=oci.core.models.CreateVnicDetails(subnet_id=subnet, assign_public_ip=True),
                        metadata={"ssh_authorized_keys": ssh_public_key(), "user_data": user_data})).data
                    print(f"launching {ocpus} OCPU / {mem} GB in {ad}")
                    break
                except oci.exceptions.ServiceError as exc:
                    last_error = exc
                    print(f"  {ad} {ocpus}/{mem}: {exc.message[:120]}")
                    # Back-to-back launch attempts trip Oracle's per-tenant rate limit
                    # ("Too many requests"), which then fails the next shape too.
                    time.sleep(60 if exc.status == 429 else 20)
            if inst:
                break
        if inst is None:
            sys.exit(f"Could not launch an Always Free ARM server anywhere right now: {last_error.message}. "
                     "Free capacity frees up over time; re-run this script later.")
    inst = wait(lambda: compute.get_instance(inst.id).data, lambda i: i.lifecycle_state == "RUNNING")
    ip = public_ip(config, compartment, inst.id)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"instance_id": inst.id, "ip": ip, "region": config["region"],
                                 "ssh_key": str(SSH_KEY)}, indent=1))
    print(f"RUNNING at {ip}")


if __name__ == "__main__":
    main()
