#!/bin/bash
# 2026-12-01 A800 mixed schedule (hb训练部署 took over the A800; user: small models first, big models keep the GPUs busy).
# gq slot item exec'd by every rank's relay. Works through notion/mix/plan-rank<R> line by line (position in pos-rank<R>);
# the plan can be appended to at any time (polled every 60 s). Ops:
#   small <job> <gpu>                 start exp2_small.sh in the background on that GPU
#   wait                              wait until no small job of this node is active
#   psi0 <task> <steps> <port> <lo> <id>   Psi-Zero 2 nodes x 8 x 32 = 512 with the partner rank (pair lo / lo+1);
#                                     ready handshake without timeout, master address in mix/psi0-<id>.addr
#   note <text>                       log only
# mix/STOP ends the loop (the relay then continues with its next item).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
M=$G/control/gc20261129/notion/mix; RK=${RANK:?DLC RANK missing}
exec >> $M/node-$RK.log 2>&1
log() { echo "$(date -u) rank $RK mix $*" | tee -a $M/mix.log; }
PL=$M/plan-rank$RK; POS=$M/pos-rank$RK
i=$(cat $POS 2>/dev/null || echo 0)
log "start (pos $i)"
while true; do
  [ -f $M/STOP ] && { log "STOP file -> exit"; exit 0; }
  mapfile -t L < <(grep -v -E '^[[:space:]]*(#|$)' $PL 2>/dev/null)
  if [ "$i" -ge "${#L[@]}" ]; then sleep 60; continue; fi
  read -r op a b c d e <<< "${L[$i]}"
  log "line $i: ${L[$i]}"
  case $op in
    small)
      setsid nohup bash $M/exp2_small.sh $a $b > /dev/null 2>&1 < /dev/null &
      sleep 30 ;;
    wait)
      while ls $M/active-*-rank$RK > /dev/null 2>&1; do sleep 60; done
      log "no small job left on this node" ;;
    psi0)
      task=$a steps=$b port=$c lo=$d id=$e; NR=$((RK - lo)); partner=$((lo + 1 - NR)); MF=$M/psi0-$id.addr
      date -u > $M/psi0-$id.ready-rank$RK
      until [ -f $M/psi0-$id.ready-rank$partner ]; do [ -f $M/STOP ] && exit 0; sleep 30; done
      # v2 (12-01): small jobs (ODE <= ~9 GB, capped) may share the GPUs -> wait until every GPU has < 20 GB in use
      until [ -z "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 20000')" ]; do sleep 20; done
      if [ $NR = 0 ]; then
        IP=$(hostname -I | awk '{print $1}'); echo "$IP" > $MF.tmp; mv $MF.tmp $MF
      else
        until [ -s $MF ]; do sleep 5; done; sleep 20
      fi
      log "psi0 $task rank $NR master $(cat $MF) port $port steps $steps"
      env -u HB_DELAY_PROB HB_FIXED_STEPS=$steps HB_CKPT_SAVE=$((steps / 10)) HB_INLOOP_TASK=$task \
        bash $G/hb_b512/psi0_multi.sh $task 2 $NR "$(cat $MF)" $port 32
      log "psi0 $task exit $?" ;;
    ode)  # ode <job> <gpu> <frac>: ODE new recipe next to the big model (ode_nv2.sh)
      setsid nohup bash $M/ode_nv2.sh $a $b $c > /dev/null 2>&1 < /dev/null &
      sleep 30 ;;
    note) log "note: $a $b $c $d $e" ;;
    *) log "unknown op $op" ;;
  esac
  i=$((i + 1)); echo $i > $POS
done
