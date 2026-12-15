#!/bin/bash
# Global training queue for BOTH A800 clusters (2026-11-23 user): whichever 4-node cluster frees up first takes the
# FRONT unclaimed item of $G/gq/queue.txt. Each relay queue (relay/ = cluster A dlc19te5fv9wtn5t, relay2/ = cluster B
# dlc1plp7nvyo11cd) holds only "cmd hb_gq_claim.sh" slots after the switch-over; the real order lives in gq/queue.txt.
# Rank 0 of the cluster claims (mkdir lock on NAS), writes gq/slot-<C>-<relay item>; all 4 ranks then exec that item.
G=$(dirname "$(realpath "$0")"); D=$G/gq
if [ "${HB_CLUSTER:-}" = B ]; then C=B; R=$G/relay2; else C=A; R=$G/relay; fi
RK=${RANK:?DLC RANK missing}; K=$(cat "$R/pos-node-$RK"); S=$D/slot-$C-$K
mkdir -p "$D/claimed"
# 2026-11-26 user: cluster B is released to other people today -> gq/stop-B makes that cluster stop claiming (it idles here)
if [ -e "$D/stop-$C" ]; then
  echo "$(date -u) cluster $C released (gq/stop-$C): not claiming"
  [ "$RK" = 0 ] && echo "$(date -u) cluster $C slot $K: released, no claim (gq/stop-$C)" >> "$D/claims.log"
  while true; do sleep 600; done
fi
if [ "$RK" = 0 ]; then
  while [ ! -s "$S" ]; do
    until mkdir "$D/lock" 2>/dev/null; do
      age=$(( $(date +%s) - $(stat -c %Y "$D/lock" 2>/dev/null || date +%s) )); [ "$age" -gt 180 ] && rmdir "$D/lock" 2>/dev/null
      sleep 3
    done
    pick=""
    while read -r kind arg _; do
      [ "$kind" = cmd ] || continue
      id=$(basename "$arg")
      [ -e "$D/claimed/$id" ] && continue
      echo "$C $K $(date -u)" > "$D/claimed/$id"; pick=$arg; break
    done < <(grep -v -E '^[[:space:]]*(#|$)' "$D/queue.txt")
    [ -n "$pick" ] && { echo "$pick" > "$S.tmp"; mv "$S.tmp" "$S"; echo "$(date -u) cluster $C slot $K claims $pick" >> "$D/claims.log"; }
    rmdir "$D/lock"
    [ -s "$S" ] || { echo "$(date -u) gq empty, cluster $C waiting"; sleep 60; }
  done
else
  until [ -s "$S" ]; do sleep 10; done
fi
A=$(cat "$S"); echo "$(date -u) gq cluster $C slot $K node $RK -> $A"
exec bash "$A"
