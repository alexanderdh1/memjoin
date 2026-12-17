#!/bin/sh
# As root in the container, with the tree in /src: prepare a normal user and hand over.
set -eu
apt-get update -qq >/dev/null
apt-get install -y -qq git systemd >/dev/null 2>&1  # systemd only for `systemd-analyze`
useradd -m tester
chown -R tester /src
exec su tester -c 'sh /src/scripts/linux_check/as_tester.sh'
