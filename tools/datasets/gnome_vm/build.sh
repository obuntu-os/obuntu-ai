#!/bin/bash
# Build the stock Ubuntu 24.04 GNOME VM for the OSWorld-like grounding corpus (see README.md here).
#   build.sh DIR     -> DIR/gnome.qcow2 (provisioned, powered off), DIR/key (VM-only ssh key)
# Public inputs only: Ubuntu's cloud image (checked against its SHA256SUMS), Ubuntu archive, Chrome and VS Code debs.
set -euo pipefail
D=$(realpath -m "${1:?usage: build.sh DIR}"); HERE=$(cd "$(dirname "$0")" && pwd)
REL=noble; IMG=$REL-server-cloudimg-amd64.img; URL=https://cloud-images.ubuntu.com/$REL/current
mkdir -p "$D"; cd "$D"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
if [ ! -f $IMG ]; then
  log "download $IMG"; wget -q -O $IMG.part $URL/$IMG; wget -q -O SHA256SUMS $URL/SHA256SUMS
  grep " \*\?$IMG\$" SHA256SUMS | sed "s/\*\?$IMG\$/$IMG.part/" | sha256sum -c -; mv $IMG.part $IMG
fi
[ -f key ] || ssh-keygen -q -t ed25519 -N '' -C gnome-corpus -f key
rm -rf seed && mkdir seed
sed "s#@SSH_PUBKEY@#$(cat key.pub)#" "$HERE/user-data.tmpl" > seed/user-data
printf 'instance-id: gnome-corpus-1\nlocal-hostname: gnome-corpus\n' > seed/meta-data
xorriso -as mkisofs -quiet -o seed.iso -V cidata -J -r seed
rm -f gnome.qcow2; qemu-img create -q -f qcow2 -F qcow2 -b "$D/$IMG" gnome.qcow2 40G
log "provision (cloud-init installs GNOME and the apps, then powers off)"
timeout 5400 qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 8G -drive file=gnome.qcow2,if=virtio \
  -drive file=seed.iso,media=cdrom -nic user,model=virtio-net-pci -display none -serial file:provision.log
grep -q 'corpus-provisioned\|Cloud-init.*finished' provision.log && log "provisioned" || { log "provision log has no finish line"; exit 1; }
