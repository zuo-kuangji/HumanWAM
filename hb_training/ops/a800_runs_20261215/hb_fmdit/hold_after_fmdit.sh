#!/bin/bash
# hb_relay cmd item (2026-11-17 15:5x user): every later training is shelved behind the FM-DiT push. This item waits
# until $G/relay/hold-fmdit-20261117/RESUME exists (created only on the user's word), then the queue continues.
G=$(dirname "$(dirname "$(realpath "$0")")")
H=$G/relay/hold-fmdit-20261117; mkdir -p $H
echo "$(date -u) node rank=${RANK:-?} $(hostname) holding after the FM-DiT pool" >> $H/log
until [ -f $H/RESUME ]; do sleep 60; done
echo "$(date -u) node rank=${RANK:-?} $(hostname) resumed" >> $H/log
exit 0
