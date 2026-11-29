#!/bin/bash
# 2026-11-29 user (via hb训练部署): GR00T second continuation. "GR00T在A18上再续训8000步，然后A17就从4000步版本开始续训16000步";
# peak lr 3e-5 (= 1e-4 x 0.3), warmup 5 %, cosine, 2 x 8 x 32 = 512, seed 42, cr4 data, in-training MSE; early stop allowed
# (user 11-29: when the in-training MSE has flattened for long enough, stop and keep the lowest-MSE checkpoint).
# Made from groot_cont_pair_h2.sh (11-28 cont8k): source checkpoint, steps and output name per node pair from the environment:
#   ranks 0,1: HB_STEPS_A HB_SRC_A HB_ROOT_A   ranks 2,3: HB_STEPS_B HB_SRC_B HB_ROOT_B   (ROOT under groot-runs-cont/)
# Checkpoints every HB_SAVE steps (1600: contains the ~80 % point of 8000 and 16000; extra points are a registered exception);
# a watcher on node 0 of each pair drops the resume state (optimizer / DeepSpeed shards) of every checkpoint but the newest,
# so only weights are kept for the extra checkpoints.
#   groot_cont2_pair_h2.sh <task ranks 0,1> <task ranks 2,3> <port A> <port B>
set -uo pipefail
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=h2_body31_hand44_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm,head
RK=${RANK:?DLC RANK missing}; MASTER0=${MASTER_ADDR:?DLC MASTER_ADDR missing}; [ "${WORLD_SIZE:?}" = 4 ]
BS=32 ACCUM=1 SAVE=${HB_SAVE:?} LR=${HB_LR:?continuation peak lr} KEEP=20
case "$RK" in
  0|1) TASK=$1 NR=$RK PORT=$3 STEPS=${HB_STEPS_A:?} SRC=${HB_SRC_A:?} ROOT=$G/groot-runs-cont/${HB_ROOT_A:?} ;;
  2|3) TASK=$2 NR=$((RK - 2)) PORT=$4 STEPS=${HB_STEPS_B:?} SRC=${HB_SRC_B:?} ROOT=$G/groot-runs-cont/${HB_ROOT_B:?} ;;
esac
SAVE_LIST=$(python3 -c "print(list(range($SAVE, $STEPS + 1, $SAVE)))")
OUT=$ROOT/production; LOGD=$ROOT/logs; mkdir -p "$OUT" "$LOGD"
LOGF=$LOGD/production.log; [ "$NR" = 0 ] || LOGF=$LOGD/production-node-$NR.log
exec > >(tee -a "$LOGF") 2>&1
date -u; hostname
if [ -f "$ROOT/production-complete.json" ]; then echo "already complete"; exit 0; fi
REC=$G/groot-data/$TASK/hb-dataset-receipt.json
[ -f "$REC" ] || { echo "dataset $TASK not prepared"; exit 3; }
[ -f "$SRC/model.safetensors.index.json" ] && [ -f "$SRC/statistics.json" ] || { echo "missing source checkpoint $SRC"; exit 4; }
MF=$ROOT/master-addr
if [ "$RK" = 0 ] || [ "$RK" = 1 ]; then MASTER=$MASTER0
elif [ "$RK" = 2 ]; then MASTER=$(hostname -I | awk '{print $1}'); echo "$MASTER $(date +%s)" > "$MF"
else
  for i in $(seq 120); do [ -s "$MF" ] && [ $(( $(date +%s) - $(cut -d' ' -f2 "$MF") )) -lt 3600 ] && break; sleep 5; done
  MASTER=$(cut -d' ' -f1 "$MF")
fi
FRAMES=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$REC")
GB=$((BS * 16)); EFF=$((GB * ACCUM))
echo "GROOT_CONT2_H2 src=$SRC task=$TASK rank=$RK node_rank=$NR master=$MASTER:$PORT frames=$FRAMES per_gpu=$BS accum=$ACCUM global=$EFF steps=$STEPS lr=$LR save=$SAVE_LIST out=$OUT"
[ "$EFF" = 512 ] || { echo "global batch must be 512"; exit 2; }
if ! ldconfig -p | grep -q 'libavutil.so.56'; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7
fi
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
PRUNE='import pathlib, shutil, sys, time
out = pathlib.Path(sys.argv[1])
ck = sorted((p for p in out.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()), key=lambda p: int(p.name.split("-")[-1]))
if len(ck) > 1 and (ck[-1] / "trainer_state.json").is_file() and time.time() - (ck[-1] / "trainer_state.json").stat().st_mtime > 120:
    for c in ck[:-1]:
        hit = list(c.glob("global_step*")) + list(c.glob("optimizer*.pt")) + list(c.glob("scheduler.pt")) + list(c.glob("rng_state*.pth")) + list(c.glob("latest")) + list(c.glob("zero_to_fp32.py"))
        for p in hit:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        if hit: print(time.strftime("%FT%TZ", time.gmtime()), "resume state dropped:", c.name, flush=True)'
if [ "$NR" = 0 ]; then ( while [ ! -f "$LOGD/exit-node-0" ]; do sleep 300; python3 -c "$PRUNE" "$OUT" >> "$LOGD/prune.log" 2>&1; done ) & fi
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export LD_LIBRARY_PATH="$ENV/lib/hbstub:${LD_LIBRARY_PATH:-}"
export PATH="$ENV/bin:$PATH" PYTHONPATH="$GR:$H" GROOT_SRC="$GR" HF_HOME="$G/hf-home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HB_AUG_LOG="$LOGD/aug-node-$NR" HB_PEAK_FILE="$LOGD/peak-production-n$NR" OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$GR"
"$ENV/bin/torchrun" --nnodes 2 --node_rank "$NR" --nproc_per_node 8 --master_addr "$MASTER" --master_port "$PORT" \
  "$H/hb_launch.py" \
  --base_model_path "$SRC" --dataset_path "$G/groot-data/$TASK" \
  --embodiment_tag NEW_EMBODIMENT --modality_config_path "$H/$CFG" \
  --tune_llm --tune_visual \
  --num_gpus 16 --output_dir "$OUT" --save_steps "$SAVE" --save_total_limit "$KEEP" --max_steps "$STEPS" \
  --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate "$LR" \
  --global_batch_size "$GB" --gradient_accumulation_steps "$ACCUM" \
  --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1
rc=$?
echo "$rc" > "$LOGD/exit-node-$NR"
if [ "$NR" = 0 ]; then
  sleep 5; python3 - "$OUT" <<'EOF'
import pathlib, shutil, sys
out = pathlib.Path(sys.argv[1])
ck = sorted((p for p in out.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()), key=lambda p: int(p.name.split("-")[-1]))
for c in ck[:-1]:  # resume state only for the latest checkpoint (weights kept)
    for p in list(c.glob("global_step*")) + list(c.glob("optimizer*.pt")) + list(c.glob("scheduler.pt")) + list(c.glob("rng_state*.pth")) + list(c.glob("latest")) + list(c.glob("zero_to_fp32.py")):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    print("resume state dropped:", c.name)
EOF
fi
if [ "$rc" = 0 ] && [ "$NR" = 0 ]; then
  python3 - "$ROOT/production-complete.json" <<EOF
import json, sys
d = {"task": "$TASK", "frames": $FRAMES, "source": "$SRC", "continuation": "weights only (fresh optimizer and LR schedule, source normalization statistics kept)",
     "recipe": "full fine-tune (tune_llm, tune_visual, projector, diffusion, vlln), fixed steps, 2 nodes x 8 x 32, no accumulation",
     "per_gpu_batch": $BS, "gradient_accumulation_steps": $ACCUM, "num_nodes": 2, "world_size": 16, "global_batch": $EFF,
     "max_steps": $STEPS, "learning_rate": $LR, "warmup_ratio": 0.05, "lr_schedule": "linear warmup 5 %, cosine to 0",
     "save_steps": $SAVE, "save_list": $SAVE_LIST, "epochs_equivalent": round($STEPS * $EFF / $FRAMES, 2),
     "owner": "2026-11-29 user: GR00T A18 +8000 from cont8k step 8000 / A17 +16000 from the 4000-step run, peak lr 3e-5; early stop allowed"}
json.dump(d, open(sys.argv[1], "w"), indent=1); print("COMPLETE", d)
EOF
fi
echo "EXIT $rc"; exit $rc
