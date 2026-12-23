#!/bin/bash
# Boot the provisioned corpus VM headless: ssh on 127.0.0.1:${PORT:-2222} (VM-only key DIR/key), QMP on DIR/qmp.sock.
# Runs on a throwaway overlay (DIR/run.qcow2), so every session starts from the same provisioned state.
set -euo pipefail
D=$(realpath -m "${1:?usage: run.sh DIR}"); cd "$D"
rm -f run.qcow2 qmp.sock; qemu-img create -q -f qcow2 -F qcow2 -b "$D/gnome.qcow2" run.qcow2
exec qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 8G -drive file=run.qcow2,if=virtio \
  -device virtio-vga,xres=1920,yres=1080 -display none \
  -nic user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:${PORT:-2222}-:22 \
  -qmp unix:qmp.sock,server,nowait -serial file:run-serial.log
