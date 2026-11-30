#!/bin/bash
# 2026-11-30 user (plan B, via hb训练部署): FastWAM A23 / B8 continued 4000 steps from the b8 continuation's total step 6000
# (runs/b8-cont2k/out/checkpoints/weights/step_002000.pt = HF fastwam b8-table-wipe/b512-cont2k/step-006000) to total 10000,
# on COMMANDED hands (data/b8cmd, rule 2026-11-27). Weights only (hb_fastwam_cont.py, before DeepSpeed init), fresh AdamW,
# peak lr 3e-5 (0.3 x 1e-4), FastWAM's 5 % warm-up (200 steps), cosine to 1 %; 4 nodes x 8 x 16 = 512, no accumulation;
# checkpoints every 1000 (= totals 7000 / 8000 / 9000 / 10000; 7000 is dropped after training, user 2026-11-30); no best
# save this time (pick between 9000 and 10000 by the in-training MSE). In-training MSE key b8c (g1cmd).
# Relay cmd item (4 nodes). Run dir runs/b8cmd-cont4k.
G=$(dirname "$(dirname "$(realpath "$0")")")
TASK=b8cmd PROF=g1 PORT=32200 STEPS=4000 SAVE=1000 LR=3e-5
F=$G/fastwam; E=$G/envs/fastwam/bin/python; R=$F/runs/b8cmd-cont4k
INIT=$F/runs/b8-cont2k/out/checkpoints/weights/step_002000.pt
RK=$RANK; M0=$MASTER_ADDR
[ -n "$RK" ] && [ -n "$M0" ] || { echo "RANK / MASTER_ADDR unset"; exit 1; }
mkdir -p $R/logs
exec > >(tee -a "$R/logs/node-$RK.log") 2>&1
date -u; hostname
[ -f $R/complete.json ] && { echo "already complete"; exit 0; }
for i in $(seq 360); do [ -f $F/data/$TASK/meta/hb_cmd_hands.ok ] && break; [ $((i % 30)) = 1 ] && echo "$(date -u) waiting for data/$TASK"; sleep 30; done
[ -f $F/data/$TASK/meta/hb_cmd_hands.ok ] && [ -s $INIT ] && [ -f $F/chosen.json ] && [ -f $F/action-init-$PROF.pt ] || { echo "SKIP fastwam $TASK cont4k: not prepared"; exit 3; }
BS=$(python3 -c "import json;print(json.load(open('$F/chosen.json'))['per_gpu_batch'])")
[ "$RK" = 0 ] && ln -sfn $TASK $F/data/$TASK-cont4k
echo "FASTWAM-CONT task=$TASK rank=$RK master=$M0:$PORT per_gpu=$BS global=$((BS * 32)) steps=$STEPS save_every=$SAVE lr=$LR init=$INIT"
if ! ldconfig -p | grep -q 'libavutil.so.56'; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7 || true; fi
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot HB_FW_PROFILE=$PROF HB_FW_INIT=$INIT
export HB_INLOOP_TASK=b8c
export NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$G/envs/fastwam/bin:$PATH
for i in $(seq 180); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; [ $((i % 12)) = 1 ] && echo "$(date -u) waiting for free GPUs"; sleep 10; done
echo "$(date -u) GPUs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) processes"
cd $F/FastWAM
$E -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --deepspeed_multinode_launcher standard --num_machines 4 --machine_rank $RK --main_process_ip $M0 --main_process_port $PORT --num_processes 32 $F/tools/hb_fastwam_cont.py "output_dir=$R/out" "batch_size=$BS" max_steps=$STEPS log_every=20 save_every=$SAVE eval_every=0 num_workers=8 wandb.enabled=false gradient_accumulation_steps=1 learning_rate=$LR 'data.train.dataset_dirs=["'$F/data/$TASK'"]' "data.train.text_embedding_cache_dir=$F/text-cache/all" "model.action_dit_pretrained_path=$F/action-init-$PROF.pt"
rc=$?
echo "$rc" > $R/logs/exit-node-$RK
if [ "$rc" = 0 ] && [ "$RK" = 0 ]; then
  python3 - "$R/complete.json" "$F/data/$TASK/meta/hb_fastwam_interface.json" "$INIT" "$LR" "$BS" <<'PYEOF'
import json, sys, time
out, iface, init, lr, bs = sys.argv[1:6]
d = dict(task="b8cmd-cont4k", base_task="b8", data="fastwam/data/b8cmd (commanded hands)", profile="g1", per_gpu_batch=int(bs),
         global_batch=int(bs) * 32, gradient_accumulation_steps=1, max_steps=4000, save_every=1000, continued_from=init,
         continued_from_step=6000, total_steps_after=10000, peak_lr=float(lr), warmup="5 % (200 steps), cosine to 1 %",
         kept_total_steps=[8000, 9000, 10000],
         recipe="native FastWAM Gaussian FM (libero_uncond_2cam224_1e-4 base), HB aug v2 + proprio perturbation; continuation: "
                "weights only, fresh AdamW, peak 0.3 x 1e-4; hands switched from measured to commanded (user 2026-11-30)",
         inloop_task="b8c", interface=json.load(open(iface)), finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
json.dump(d, open(out, 'w'), indent=1); print('COMPLETE', d)
PYEOF
fi
echo "EXIT $rc"; exit $rc
