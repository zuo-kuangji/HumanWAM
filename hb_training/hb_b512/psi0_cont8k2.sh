#!/bin/bash
# 2026-11-29: psi0_cont8k2.sh = psi0_cont8k.sh + HB_CONT_STEPS / HB_CONT_WARM (defaults 8000 / 400) + HB_SRC_TASK (source run task), HB_SAVE (checkpoint interval),
# HB_INLOOP_TASK (in-training MSE key), HB_DATASET / HB_OWNER (decision record). First use: Psi-Zero A22 (b5c) from b5.
# 2026-11-28 user: "FastWAM和Psi-Zero在A17上成功率太低了，得安排续训，和GR00T一样，各续训8000个步看看" and
# "其他的序训先不要排，就排Ψ0 的 A18，和它的A17去并列一起跑正好".
# Psi-Zero A17 / A18 (H2, cropped-v4 data, task keys a17cr4 / a18cr4) continued 8000 steps from psi0-runs/<task>/b512 ckpt_4000
# (11-28, 2 x 8 x 32 = 512, seed 292285, 4000 steps): weights only (fresh optimizer), peak learning rates = the from-scratch
# peaks (action header / mm projector 1e-4, vision tower 1e-5, language backbone 1e-6; as the GR00T A17/A18 continuation),
# warmup 400 steps (5 %), cosine to 0; checkpoints 6400 and 8000 (= total 10400 / 12000); same data and normalization
# statistics; 2 nodes x 8 x 32 = 512 (no accumulation), seed 292285, HB aug v2. Output psi0-runs/<task>/cont8k.
# Usage (relay item): psi0_cont8k.sh <task> <port> on ranks 0,1 (master = DLC master) or on ranks 2,3 (master = rank 2).
# Same mechanism as psi0_cont_b6v6.sh (HB_INIT_WEIGHTS, HB_STATS_PATH, hb_args decision).
set -uo pipefail
TASK=${1:?task} NN=2 BS=32 PORT=${2:?port} STEPS=${HB_CONT_STEPS:-8000} SAVE=${HB_SAVE:-6400} WARM=${HB_CONT_WARM:-400}
R0=${RANK:?}; M0=${MASTER_ADDR:?}; R=$((R0 % 2))
H0=$(dirname "$(realpath "$0")"); G=$(dirname "$H0"); export G
H=$G/hb_psi0; PSI=$G/HumanWAM/third_party/Psi0; ENV=$G/envs/psi0; PY=$ENV/bin/python
MF=$G/psi0-runs/.cont8k-$TASK-master-addr
case "$R0" in
  0|1) MASTER=$M0 ;;
  2) MASTER=$(hostname -I | awk '{print $1}'); echo "$MASTER $(date +%s)" > "$MF" ;;
  3) for i in $(seq 120); do [ -s "$MF" ] && [ $(( $(date +%s) - $(cut -d' ' -f2 "$MF") )) -lt 3600 ] && break; sleep 5; done
     MASTER=$(cut -d' ' -f1 "$MF") ;;
esac
CK=$(ls -d $G/psi0-runs/${HB_SRC_TASK:-$TASK}/b512/train/finetune/*/checkpoints/ckpt_4000 | head -1)
export HB_INIT_WEIGHTS=$CK/model.safetensors
export HB_STATS_PATH=$G/psi0-data/$TASK/meta/stats_psi0.json
unset HB_DELAY_PROB
ROOT=$G/psi0-runs/$TASK/cont8k; LOGD=$ROOT/logs; DEC=$ROOT/decision.json
mkdir -p "$LOGD"
exec > >(tee -a "$LOGD/node-$R.log") 2>&1
date -u; hostname; echo "PSI0_CONT task=$TASK dlc_rank=$R0 node_rank=$R master=$MASTER port=$PORT per_gpu=$BS nnodes=$NN global=512 steps=$STEPS init=$HB_INIT_WEIGHTS stats=$HB_STATS_PATH"
[ -f "$ROOT/production-complete.json" ] && { echo "already complete"; exit 0; }
[ -s "$HB_INIT_WEIGHTS" ] && [ -s "$HB_STATS_PATH" ] || { echo "missing init weights / stats"; exit 4; }
unset RANK WORLD_SIZE MASTER_ADDR MASTER_PORT LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export HB_WORLD=$((NN * 8)) PATH="$ENV/bin:$PATH" PYTHONPATH="$PSI/src:$H" PSI_SRC="$PSI" HB_AUG_DIR="$G/hb_groot"
export HF_HOME="$G/hf-home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE="/tmp/hb_psi0_hfds_$(id -u)"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled TQDM_MININTERVAL=30
export NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
ulimit -n 65535 || true
cd "$PSI"
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
export HB_BS=$BS HB_NN=$NN HB_STEPS=$STEPS HB_SAVE=$SAVE HB_WARM=$WARM
if [ "$R" = 0 ] && [ ! -s "$DEC" ]; then
  "$PY" - "$TASK" "$DEC" <<'PY'
import json, os, sys
import hb_args as HA
t, out = sys.argv[1], sys.argv[2]
r = HA.receipt(t); d = HA.plan(r["frames"], int(os.environ["HB_BS"]))
assert d["global_batch"] == 512, d
st, sv, wu = int(os.environ["HB_STEPS"]), int(os.environ["HB_SAVE"]), int(os.environ["HB_WARM"])
ds = os.environ.get("HB_DATASET") or {"a17cr4": "humanoid-benchmark/a17-unscrew-bottle @f7105314", "a18cr4": "humanoid-benchmark/a18-pour-water @73fd5225"}.get(t, t)
d.update(steps=st, save_steps=sv, warmup_steps=wu, epochs_equivalent=round(st * 512 / r["frames"], 2),
         lr_scale=1.0, learning_rates={"action_header": 1e-4, "mm_projector": 1e-4, "vision_tower": 1e-5, "lang_backbone": 1e-6})
d.update(task=t, robot=r.get("robot"), state_dim=r["state_dim"], action_dim=r["action_dim"], image_keys=r["image_keys"],
         num_nodes=int(os.environ["HB_NN"]), continued_from=os.environ["HB_INIT_WEIGHTS"], stats_path=os.environ["HB_STATS_PATH"],
         dataset=ds, source_run={"frames": r["frames"], "global_batch": 512, "steps": 4000, "seed": 292285},
         owner=os.environ.get("HB_OWNER", "2026-11-28: Psi-Zero A17 / A18 continued 8000 steps (peak = the from-scratch peaks)"), source_task=os.environ.get("HB_SRC_TASK", t), inloop_task=os.environ.get("HB_INLOOP_TASK") or t,
         note=f"continuation, weights only; 2 nodes x 8 GPUs x 32 = 512; total steps {4000 + st}")
json.dump(d, open(out, "w"), indent=2); print("DECISION", d)
PY
fi
for i in $(seq 240); do [ -s "$DEC" ] && break; sleep 5; done
mapfile -t ARGS < <("$PY" "$H/hb_args.py" args "$TASK" --decision "$DEC" --out "$ROOT/train" --timestamp cont8k)
[ "${#ARGS[@]}" -gt 50 ] || { echo "hb_args failed"; exit 5; }
export HB_CONT_LR_SCALE=1.0
for a in --train.learning_rate=1e-4 --model.mm-projector-lr=1e-4 --model.vision-tower-lr=1e-5 --model.lang-backbone-lr=1e-6 \
         --train.max_training_steps=$STEPS --train.warmup_steps=$WARM --train.checkpointing_steps=$SAVE --seed=292285; do
  printf '%s\n' "${ARGS[@]}" | grep -qx -- "$a" || { echo "continuation arg not applied: $a"; exit 7; }
done
printf '%s\n' "${ARGS[@]}" | grep -q -- "--data.transform.field.stat-path=$HB_STATS_PATH" || { echo "stats path not applied"; exit 6; }
[ "$R" != 0 ] || printf '%s\n' "${ARGS[@]}" > "$ROOT/train_args.txt"
export HB_AUG_LOG="$LOGD/aug-node$R"
torchrun --nnodes $NN --node_rank "$R" --nproc_per_node 8 --master_addr "$MASTER" --master_port "$PORT" "$H/hb_train.py" "${ARGS[@]}"
rc=$?
echo "$rc" > "$LOGD/prod-node-$R.exit"
[ "$R" = 0 ] && [ "$rc" = 0 ] && cp "$DEC" "$ROOT/production-complete.json"
echo "EXIT $rc"; exit $rc
