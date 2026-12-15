#!/bin/bash
# hb_relay cmd item (2026-11-17 15:5x user, deadline in 4 h): FM-DiT continuation pool on all 4 nodes. Every node claims
# jobs of $G/fmdit/jobs.txt (atomic mkdir claims/<id>) and runs up to FMDIT_SLOTS single-GPU trainings at once
# (evaluation/baselines/train.py --init-from <collaborator checkpoint>, one GPU and <workers> loader workers each).
# Job line: <id> <dataset dir> <contract> <episodes> <init checkpoint dir> <steps> <lr> <warmup> <save_every> <workers>
# The item ends on a node when $G/fmdit/STOP exists and none of its runs is alive (runs are never killed by STOP).
G=$(dirname "$(dirname "$(realpath "$0")")")
P=$(dirname "$G")
F=$G/fmdit; PY=$P/venv/bin/python
NODE=${RANK:?DLC RANK missing}; MAXRUN=${FMDIT_SLOTS:-3}
mkdir -p $F/claims $F/runs $F/logs
exec > >(tee -a "$F/logs/pool-node-$NODE.log") 2>&1
echo "$(date) fmdit pool node $NODE $(hostname) slots $MAXRUN"
unset WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
declare -A PIDOF GPUOF
while true; do
  for id in "${!PIDOF[@]}"; do
    if ! kill -0 "${PIDOF[$id]}" 2>/dev/null; then
      wait "${PIDOF[$id]}"; rc=$?
      echo "$rc" > "$F/runs/$id/rc"; echo "$(date) $id finished rc=$rc (gpu ${GPUOF[$id]})"
      unset "PIDOF[$id]" "GPUOF[$id]"
    fi
  done
  if [ -f "$F/STOP" ] && [ "${#PIDOF[@]}" = 0 ]; then echo "$(date) STOP and idle: leaving the pool"; break; fi
  if [ ! -f "$F/STOP" ] && [ "${#PIDOF[@]}" -lt "$MAXRUN" ] && [ -f "$F/jobs.txt" ]; then
    while read -r id ds contract eps init steps lr warm save workers; do
      [[ -z "$id" || "$id" == \#* ]] && continue
      [ "${#PIDOF[@]}" -ge "$MAXRUN" ] && break
      [ -n "$workers" ] || continue
      mkdir "$F/claims/$id" 2>/dev/null || continue
      echo "node $NODE $(hostname) $(date)" > "$F/claims/$id/by"
      used=" ${GPUOF[*]} "; gpu=""
      for g in 0 1 2 3 4 5 6 7; do [[ "$used" == *" $g "* ]] || { gpu=$g; break; }; done
      R=$F/runs/$id; mkdir -p "$R"
      echo "$(date) start $id on gpu $gpu: steps $steps lr $lr warmup $warm save $save workers $workers init $init"
      ( cd "$F/code" && CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=2 exec "$PY" -I evaluation/baselines/train.py \
          --policy fm_dit --contract "$contract" --dataset "$ds" --episodes "$eps" --init-from "$init" --out "$R" \
          --steps "$steps" --batch-size 64 --lr "$lr" --warmup "$warm" --save-every "$save" --log-every 100 \
          --workers "$workers" --cache-dir /root/hb_models/baselines/cache --device cuda:0 ) > "$R/train-node-$NODE.log" 2>&1 &
      PIDOF[$id]=$!; GPUOF[$id]=$gpu
    done < "$F/jobs.txt"
  fi
  sleep 20
done
exit 0
