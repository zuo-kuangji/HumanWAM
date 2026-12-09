#!/bin/bash
# 2026-12-09 H2 copy of groot_pair2x32_g1_scaled_r.sh (modality config h2_body31_hand44_h16.py, body keys with head), as groot_pair2x32_h2_scaled.sh.
# 2026-12-06 segmented-resume copy (HB_SEG: extra full checkpoints every HB_SEG steps, HB_GROOT_EXTRA appended to the trainer args) of groot_pair2x32_g1_scaled.sh.
# 2026-11-30 G1 copy of groot_pair2x32_h2_scaled.sh (Notion plan A: b6v7c / b7gv3c): G1 modality config g1_feedback76_h16.py, body state keys without head; otherwise identical.
# 2026-11-28 scaled copy of the r80 launcher: STEPS / SAVE from HB_STEPS / HB_SAVE (user 11-28: steps scale with the mean episode length vs A20 basket v2, ceil to 1000; ckpt ~80 % + last).
# 2026-11-27 r80 copy (big-model checkpoint rule, protocol.yaml interface.save_rule): checkpoints 3200 and 4000 (HF Trainer also saves the last step) only.
# H2 2-camera (head + chest) copy of groot_pair2x32.sh (2026-11-14 18:2x user). Relay cmd helper (2026-11-14 user rule): two GR00T trainings in parallel, each global batch 512 = 2 nodes x 8 GPUs x 32
# per GPU, NO gradient accumulation, full fine-tune from the GR00T N1.7 base, 4000 steps, lr 1e-4, warmup 5 %,
# wd 1e-5, checkpoints 2000..4000 every 500, HB aug v2 + A20 proprio (hb_launch.py).
#   groot_pair2x32.sh <task for nodes 0,1> <task for nodes 2,3> <port A> <port B>
# Waits (up to 3 h) for groot-data/<task>. Output groot-runs-2x32/<task> (auto-upload job groot2x32 -> groot/<task dir>/b512/).
set -uo pipefail
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=h2_body31_hand44_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm,head
RK=${RANK:?DLC RANK missing}; MASTER0=${MASTER_ADDR:?DLC MASTER_ADDR missing}; [ "${WORLD_SIZE:?}" = 4 ]
BS=32 ACCUM=1 SAVE=${HB_SAVE:?} STEPS=${HB_STEPS:?} LR=1e-4 KEEP=2 SAVE_LIST=$(python3 -c "print(list(range($SAVE, $STEPS + 1, $SAVE)))") SRC=$G/models/groot-n17-base
case "$RK" in
  0|1) TASK=$1 NR=$RK PORT=$3 ;;
  2|3) TASK=$2 NR=$((RK - 2)) PORT=$4 ;;
esac
OV=$G/control/save-override/groot-$TASK  # 2026-11-30 user: keep 60 % / 80 % / last (interval 20 %, keep 3)
[ -s "$OV" ] && read -r SAVE KEEP SAVE_LIST < "$OV"
[ -s "$OV" ] && export HB_SAVE_LIST=$(echo "$SAVE_LIST" | tr -d "[] ")  # hb_save_policy.py
[ -n "${HB_SEG:-}" ] && [ -s "$G/control/save-override/seg-groot-$TASK" ] && HB_SEG=$(head -1 "$G/control/save-override/seg-groot-$TASK")  # 2026-12-06 hb训练部署: shorter segments for a task whose weakest node has little host-RAM margin (C6 v2 worker-0: 61 GB left at 1000 steps)
if [ -n "${HB_SEG:-}" ]; then  # 2026-12-06: full (resumable) checkpoints every HB_SEG steps on top of the release list
  HB_SAVE_LIST=$(python3 -c "import sys; a, n, l = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; print(','.join(map(str, sorted(set(range(a, n + 1, a)) | {int(x) for x in l.split(',') if x}))))" "$HB_SEG" "$STEPS" "${HB_SAVE_LIST:-}")
  export HB_SAVE_LIST; KEEP=1000
fi
ROOT=$G/groot-runs-2x32/$TASK; OUT=$ROOT/production; LOGD=$ROOT/logs; mkdir -p "$OUT" "$LOGD"
LOGF=$LOGD/production.log; [ "$NR" = 0 ] || LOGF=$LOGD/production-node-$NR.log
exec > >(tee -a "$LOGF") 2>&1
date -u; hostname
if [ -f "$ROOT/production-complete.json" ]; then echo "already complete"; exit 0; fi
REC=$G/groot-data/$TASK/hb-dataset-receipt.json
for i in $(seq 1080); do [ -f "$REC" ] && break; [ $((i % 60)) = 1 ] && echo "$(date -u) waiting for $REC"; sleep 10; done
[ -f "$REC" ] || { echo "dataset $TASK not prepared"; exit 3; }
MF=$ROOT/master-addr
if [ "$RK" = 0 ] || [ "$RK" = 1 ]; then MASTER=$MASTER0
elif [ "$RK" = 2 ]; then MASTER=$(hostname -I | awk '{print $1}'); echo "$MASTER $(date +%s)" > "$MF"
else
  for i in $(seq 120); do [ -s "$MF" ] && [ $(( $(date +%s) - $(cut -d' ' -f2 "$MF") )) -lt 3600 ] && break; sleep 5; done
  MASTER=$(cut -d' ' -f1 "$MF")
fi
FRAMES=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$REC")
GB=$((BS * 16)); EFF=$((GB * ACCUM))
echo "GROOT_PAIR2X32 task=$TASK rank=$RK node_rank=$NR master=$MASTER:$PORT frames=$FRAMES per_gpu=$BS accum=$ACCUM global=$EFF steps=$STEPS lr=$LR out=$OUT"
[ "$EFF" = 512 ] || { echo "global batch must be 512"; exit 2; }
if ! ldconfig -p | grep -q 'libavutil.so.56'; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7
fi
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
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
  --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1 ${HB_GROOT_EXTRA:-}
rc=$?
echo "$rc" > "$LOGD/exit-node-$NR"
if [ "$rc" = 0 ] && [ "$NR" = 0 ]; then
  python3 - "$OUT" <<'EOF'
import pathlib, shutil, sys
out = pathlib.Path(sys.argv[1])
ck = sorted((p for p in out.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()), key=lambda p: int(p.name.split("-")[-1]))
for c in ck[:-1]:  # resume state only for the latest checkpoint (weights kept)
    for p in list(c.glob("global_step*")) + list(c.glob("optimizer*.pt")) + list(c.glob("scheduler.pt")) + list(c.glob("rng_state*.pth")) + list(c.glob("latest")) + list(c.glob("zero_to_fp32.py")):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    print("resume state dropped:", c.name)
EOF
  python3 - "$ROOT/production-complete.json" <<EOF
import json, sys
d = {"task": "$TASK", "frames": $FRAMES, "source": "$SRC",
     "recipe": "full fine-tune (tune_llm, tune_visual, projector, diffusion, vlln), fixed steps, 2 nodes x 8 x 32, no accumulation",
     "per_gpu_batch": $BS, "gradient_accumulation_steps": $ACCUM, "num_nodes": 2, "world_size": 16, "global_batch": $EFF,
     "max_steps": $STEPS, "learning_rate": $LR, "warmup_ratio": 0.05, "lr_schedule": "linear warmup 5 %, cosine to 0",
     "save_steps": $SAVE, "save_list": $SAVE_LIST, "epochs_equivalent": round($STEPS * $EFF / $FRAMES, 2)}
json.dump(d, open(sys.argv[1], "w"), indent=1); print("COMPLETE", d)
EOF
fi
echo "EXIT $rc"; exit $rc
