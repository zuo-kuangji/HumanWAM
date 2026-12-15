#!/bin/bash
# 2026-11-25 (user 11-24): one run of the basket single-variable ablation (A20 basket v2, the production data views:
# GR00T groot-data/basketv2p, Psi-Zero basketv2p, FastWAM fastwam/data/basketv2, FLASH / ACT / FM-DiT basket-trimv2-c4df4d4).
# Trains with the model's PRODUCTION schedule (GR00T / Psi-Zero / FastWAM / ACT / FM-DiT 4000 steps, FLASH 16000) and
# stops once the in-training MSE of step 1000 is written (HB_INLOOP_EVERY=100 -> nMSE at 100..1000). No checkpoints,
# no gradient accumulation, augmentation v2 as in production. Only layout / batch / seed differ between runs.
#   abl_run.sh <name> <model> <nnodes> <gpus_per_node> <per_gpu> <seed> <node_index> <master_ip> <port> <gpu_list>
set -uo pipefail
NAME=$1 MODEL=$2 NN=$3 K=$4 B=$5 SEED=$6 NI=$7 MASTER=$8 PORT=$9 GPUS=${10}
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); P=$(dirname "$G"); RD=$G/ablation-20261125/$NAME; STOP=1000
mkdir -p $RD/logs; LOGF=$RD/logs/node-$NI.log; exec >> "$LOGF" 2>&1
NG=$((NN * K)); GB=$((B * NG))
echo "$(date -u) ABL $NAME model=$MODEL nodes=$NN gpus/node=$K per_gpu=$B global=$GB seed=$SEED node_index=$NI master=$MASTER:$PORT gpus=$GPUS host=$(hostname)"
[ -f $RD/DONE ] && { echo "already done"; exit 0; }
rm -f $RD/STOP_ALL
if [ "$NI" = 0 ]; then
  for f in $(find $RD -name inloop-mse.jsonl 2>/dev/null); do mv $f $f.old-$(date +%s); done   # a failed earlier attempt
  printf '{"name":"%s","model":"%s","nnodes":%s,"gpus_per_node":%s,"per_gpu_batch":%s,"global_batch":%s,"seed":%s,"stop_step":%s,"inloop_every":100,"data":"A20 basket v2 (c4df4d4)"}\n' \
    $NAME $MODEL $NN $K $B $GB $SEED $STOP > $RD/meta.json
fi
for i in $(seq 60); do busy=0; for g in ${GPUS//,/ }; do [ -n "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && busy=1; done; [ $busy = 0 ] && break; sleep 10; done
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export CUDA_VISIBLE_DEVICES=$GPUS HB_INLOOP_EVERY=100 HB_AUG_SEED=$SEED NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$NN" = 1 ]; then TR=(--standalone --nnodes 1 --nproc_per_node $K); else TR=(--nnodes $NN --node_rank $NI --nproc_per_node $K --master_addr $MASTER --master_port $PORT); fi
needav() { ldconfig -p | grep -q 'libavutil.so.56' || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7 || true; }; }
case $MODEL in
  groot)   # = hb_groot/groot_pair2x32.sh except layout, save_steps, output dir
    GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; needav
    export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm
    export LD_LIBRARY_PATH="$ENV/lib/hbstub:${LD_LIBRARY_PATH:-}" PATH="$ENV/bin:$PATH" PYTHONPATH="$GR:$G/hb_groot" GROOT_SRC=$GR
    export HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HB_AUG_LOG=$RD/logs/aug-$NI HB_PEAK_FILE=$RD/logs/peak-$NI
    cd $GR
    setsid $ENV/bin/torchrun "${TR[@]}" $G/hb_groot/hb_launch.py --base_model_path $G/models/groot-n17-base --dataset_path $G/groot-data/basketv2p \
      --embodiment_tag NEW_EMBODIMENT --modality_config_path $G/hb_groot/g1_feedback76_h16.py --tune_llm --tune_visual \
      --num_gpus $NG --output_dir $RD/out --save_steps 1000000 --save_total_limit 1 --max_steps 4000 \
      --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate 1e-4 --global_batch_size $GB --gradient_accumulation_steps 1 \
      --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1 < /dev/null &
    ;;
  psi0)    # = hb_b512/psi0_multi.sh except decision (layout), seed, output dir
    PSI=$G/HumanWAM/third_party/Psi0; ENV=$G/envs/psi0; PY=$ENV/bin/python
    export G HB_WORLD=$NG HB_BS=$B HB_NN=$NN PATH="$ENV/bin:$PATH" PYTHONPATH="$PSI/src:$G/hb_psi0" PSI_SRC=$PSI HB_AUG_DIR=$G/hb_groot
    export HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/hb_psi0_hfds_abl_$NAME HB_AUG_LOG=$RD/logs/aug-$NI TQDM_MININTERVAL=30
    unset HB_DELAY_PROB; ulimit -n 65535 || true
    DEC=$RD/decision.json
    if [ "$NI" = 0 ]; then python3 - $H/psi0_decision_template.json $DEC $B $GB $NN <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d.update(per_gpu_batch=int(sys.argv[3]), global_batch=int(sys.argv[4]), num_nodes=int(sys.argv[5]),
    note='basket ablation 2026-11-25'); json.dump(d, open(sys.argv[2], 'w'), indent=2)
PY
    fi
    for i in $(seq 60); do [ -s $DEC ] && break; sleep 5; done
    mapfile -t ARGS < <($PY $G/hb_psi0/hb_args.py args basketv2p --decision $DEC --out $RD/train --timestamp abl)
    [ "${#ARGS[@]}" -gt 50 ] || { echo "hb_args failed"; exit 5; }
    for i in "${!ARGS[@]}"; do ARGS[$i]=${ARGS[$i]//292285/$SEED}; done   # --seed and hb-bias-seed
    printf '%s\n' "${ARGS[@]}" > $RD/train_args-$NI.txt
    cd $PSI
    setsid torchrun "${TR[@]}" $G/hb_psi0/hb_train.py "${ARGS[@]}" < /dev/null &
    ;;
  fastwam) # = hb_fastwam/fastwam_task.sh except layout, batch, seed, save, output dir
    F=$G/fastwam; E=$G/envs/fastwam/bin/python; needav
    export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot HB_FW_PROFILE=g1
    export PATH=$G/envs/fastwam/bin:$PATH
    [ "$NN" = 1 ] && MASTER=127.0.0.1
    cd $F/FastWAM
    setsid $E -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --deepspeed_multinode_launcher standard \
      --num_machines $NN --machine_rank $NI --main_process_ip $MASTER --main_process_port $PORT --num_processes $NG \
      $F/tools/hb_fastwam_train.py "output_dir=$RD/out" "batch_size=$B" max_steps=4000 log_every=10 save_every=1000000 eval_every=0 \
      num_workers=8 wandb.enabled=false gradient_accumulation_steps=1 seed=$SEED "data.train.dataset_dirs=[\"$F/data/basketv2\"]" \
      "data.train.text_embedding_cache_dir=$F/text-cache/all" "model.action_dit_pretrained_path=$F/action-init-g1.pt" < /dev/null &
    ;;
  flash|act|fm_dit)  # hb_baselines single-GPU trainer, published defaults per policy; FLASH 16000-step schedule, ACT / FM-DiT 4000
    BB=$P/Humanoid_benchmark-bai; PY=$G/envs/hb-baselines/bin/python
    case $MODEL in flash) ST=12000 ;; *) ST=4000 ;; esac
    cd $BB
    setsid $PY -I evaluation/baselines/train.py --policy $MODEL --contract g1_sonic_dfx6 --dataset $P/basket-trimv2-c4df4d4/data \
      --out $RD/out --steps $ST --batch-size $B --workers 16 --save-every 1000000 --log-every 10 --seed $SEED \
      --cache-dir $G/flash-cache/basketv2 --inloop-task basketv2 --inloop-code $G/eval-action-mse < /dev/null &
    ;;
  *) echo "unknown model $MODEL"; exit 64 ;;
esac
TP=$!; T0=$(date +%s); echo "$(date -u) launched pid $TP"
while kill -0 $TP 2>/dev/null; do
  s=$(find $RD -name inloop-mse.jsonl -exec cat {} + 2>/dev/null | grep -oE '"step": *[0-9]+' | grep -oE '[0-9]+' | sort -n | tail -1)
  if [ -n "$s" ] && [ "$s" -ge $STOP ]; then echo "$(date -u) ABL_STOP $NAME at in-loop step $s"; break; fi
  [ -f $RD/STOP_ALL ] && { echo "$(date -u) ABL_STOP_ALL seen"; break; }
  if [ $(( $(date +%s) - T0 )) -gt 14400 ]; then echo "$(date -u) ABL_TIMEOUT"; break; fi
  sleep 15
done
kill -0 $TP 2>/dev/null || echo "$(date -u) trainer exited by itself"
touch $RD/STOP_ALL
kill -TERM -- -$TP 2>/dev/null; pkill -TERM -f "$RD/" 2>/dev/null; sleep 20
kill -KILL -- -$TP 2>/dev/null; pkill -KILL -f "$RD/" 2>/dev/null; wait $TP 2>/dev/null
rm -rf $RD/out/checkpoint-* $RD/out/checkpoints $RD/out/*.pt $RD/train/*/*/checkpoints 2>/dev/null
if [ "$NI" = 0 ] && [ -n "${s:-}" ] && [ "${s:-0}" -ge $STOP ]; then touch $RD/DONE; fi
echo "$(date -u) ABL_END $NAME last_inloop_step=${s:-none}"
