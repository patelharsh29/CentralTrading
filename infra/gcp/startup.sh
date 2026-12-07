#!/bin/sh
# Boot script for the Google Cloud e2-micro (runs as root on every boot, so
# every step is idempotent). Installs Docker, adds swap, schedules backups.
set -eu

# 1 GB of RAM is tight for the API + worker; 2 GB of swap absorbs the model
# build's peak instead of letting the kernel kill a process.
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
swapon -a
sysctl -q vm.swappiness=10

if ! command -v docker >/dev/null; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2 rsync
  usermod -aG docker ubuntu
  systemctl enable --now docker
fi

echo '15 3 * * * ubuntu /bin/sh /home/ubuntu/app/backup.sh >> /home/ubuntu/backups.log 2>&1' \
  > /etc/cron.d/central-trading-backup
touch /var/lib/central-trading-ready
