#!/bin/bash
# Relay for the SECOND A800 cluster (DLC dlc1plp7nvyo11cd, 4 x 8 A800, handed over 2026-11-23 by the user).
# Same logic as hb_relay.sh but its own directory $G/relay2 (queue, pos, barrier, logs), so node ranks never
# collide with the first cluster (dlc19te5fv9wtn5t, $G/relay). Start once on EVERY node of cluster B:
#   HB_CLUSTER=B setsid nohup bash $G/hb_relay2.sh > /dev/null 2>&1 < /dev/null &
G=$(dirname "$(realpath "$0")")
R=$G/relay2
Q=$R/queue.txt
[ "${HB_CLUSTER:-}" = B ] || { echo "hb_relay2: set HB_CLUSTER=B (cluster dlc1plp7nvyo11cd only)"; exit 64; }
NODE=${RANK:?DLC RANK missing}
mkdir -p "$R"
exec >> "$R/node-$NODE.log" 2>&1
exec 9> "$R/lock-node-$NODE"
flock -n 9 || { echo "$(date -u) relay2 already running on node $NODE"; exit 1; }
echo "$(date -u) relay2 start node $NODE host $(hostname) ip $(hostname -I | awk '{print $1}') MASTER_ADDR=${MASTER_ADDR:-} WORLD_SIZE=${WORLD_SIZE:-}"
busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_gpu_free() {
  local t=0
  while busy; do
    [ $((t % 600)) = 0 ] && { echo "$(date -u) waiting for free GPUs"; nvidia-smi --query-compute-apps=pid,process_name --format=csv; }
    sleep 20; t=$((t + 20))
  done
}
barrier() { local n; for n in 0 1 2 3; do until [ -f "$R/item-$1-done-node-$n" ]; do sleep 20; done; done; }
pos=$(cat "$R/pos-node-$NODE" 2>/dev/null || echo 0)
while true; do
  mapfile -t L < <(grep -v -E '^[[:space:]]*(#|$)' "$Q" 2>/dev/null)
  if [ "$pos" -ge "${#L[@]}" ]; then sleep 60; continue; fi
  read -r kind arg _ <<< "${L[$pos]}"
  k=$pos
  [ "$k" = 0 ] || barrier $((k - 1))
  wait_gpu_free
  echo "$(date -u) item $k start: $kind $arg"
  case $kind in
    cmd) bash "$arg"; rc=$? ;;
    *)   echo "unknown item kind $kind (relay2 runs cmd items only)"; rc=99 ;;
  esac
  echo "$(date -u) item $k end: $kind $arg rc=$rc"
  echo "$rc" > "$R/item-$k-done-node-$NODE"
  pos=$((k + 1))
  echo "$pos" > "$R/pos-node-$NODE"
done
