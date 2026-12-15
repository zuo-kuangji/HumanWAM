"""2026-11-14 14:2x user: continue GR00T and Psi-Zero basket from their final checkpoints for 4000 more steps on
HF a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40 (same 100 seeds, pre-reach waits trimmed, 54,433 frames).
  GR00T (2 nodes x 8 x 32, no accumulation = 512, user rule 2026-11-14), two runs in parallel:
    nodes 0,1: from groot-runs-ft512/basket/production/checkpoint-4000 (b512, 4 nodes x 8 x accum 2)
    nodes 2,3: from groot-runs-ft4k/basket/production/checkpoint-4000  (b256, 1 node x 32)
  Psi-Zero (4 nodes x 8 x 16 = 512, as the aligned run): from psi0-runs/basket/aligned ckpt_4000.
Weights only (fresh optimizer, fresh warmup + cosine LR over 4000 steps, same recipe/augmentation as the source run).
Normalization: the source checkpoint's (v1) statistics are kept, so the network's input/output scaling is unchanged.
    python cont_setup.py $P
"""
import os, re, shutil, sys
from pathlib import Path

P = Path(sys.argv[1]); G = P / "policies-20261109"; H = G / "hb_groot"; S = G / "hb_psi0"
TAG = ".bak-cont-20261114"
SRC = 'P / "basket-trimv2-c4df4d4/data"'


def bak(f):
    b = f.with_name("." + f.name + TAG)
    if not b.exists():
        shutil.copy2(f, b)


def write(path, text):
    path.write_text(text); os.chmod(path, 0o755); print("WROTE", path.relative_to(G))


# ---- 1. task key basketv2 in the GR00T / Psi-Zero data preparers and hb_args ----------------------------------
f = H / "prepare_groot_data.py"; s = f.read_text()
if '"basketv2"' not in s:
    bak(f)
    s = s.replace('    "trolley": (', f'    "basketv2": ({SRC}, None),  # HF a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40 (user 2026-11-14)\n    "trolley": (', 1)
    assert '"basketv2"' in s; f.write_text(s); print("EDIT", f.name)
f = S / "prepare_data.py"; s = f.read_text()
if '"basketv2"' not in s:
    bak(f)
    m = re.search(r'^    "basket": \(.*$', s, re.M); assert m
    s = s[:m.end()] + f'\n    "basketv2": ({SRC}, None, "g1"),  # HF a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40 (user 2026-11-14)' + s[m.end():]
    f.write_text(s); print("EDIT", f.name)
f = S / "hb_args.py"; s = f.read_text()
if '"basketv2"' not in s:
    bak(f)
    s = s.replace('TASKS = ("b6", "basket", ', 'TASKS = ("b6", "basket", "basketv2", ', 1)
    old = '    stats = str(DATA / task / "meta" / "stats_psi0.json")\n'
    assert old in s
    s = s.replace(old, '    stats = os.environ.get("HB_STATS_PATH") or str(DATA / task / "meta" / "stats_psi0.json")  # continuation: source run stats\n', 1)
    assert '"basketv2"' in s; f.write_text(s); print("EDIT", f.name)

# ---- 2. Psi-Zero: optional full-model warm start (HB_INIT_WEIGHTS = <ckpt>/model.safetensors) ------------------
f = S / "hb_patches.py"; s = f.read_text()
if "HB_INIT_WEIGHTS" not in s:
    bak(f)
    anchor = '        if self.train_cfg.data_parallel == "deepspeed":  # native finetune.py:358-361\n'
    assert anchor in s
    add = '''        init_w = os.environ.get("HB_INIT_WEIGHTS")
        if init_w:  # 2026-11-14 continuation: every tensor of the finished run's model, strict
            from safetensors.torch import load_file
            sd = load_file(init_w)
            msd = self.model.state_dict()
            missing = sorted(set(msd) - set(sd)); unexpected = sorted(set(sd) - set(msd))
            ptr = {msd[k].data_ptr(): k for k in msd if k in sd}
            tied = [k for k in missing if msd[k].data_ptr() in ptr]
            bad_shape = [k for k in sd if k in msd and tuple(sd[k].shape) != tuple(msd[k].shape)]
            if unexpected or bad_shape or set(missing) - set(tied):
                raise RuntimeError(f"HB_INIT_WEIGHTS mismatch: missing {sorted(set(missing) - set(tied))[:20]} "
                                   f"unexpected {unexpected[:20]} shape {bad_shape[:20]}")
            self.model.load_state_dict(sd, strict=False)
            after = self.model.state_dict()
            for k in list(sd)[:: max(1, len(sd) // 16)]:
                if not torch.equal(after[k].detach().cpu().to(sd[k].dtype), sd[k]):
                    raise RuntimeError(f"HB_INIT_WEIGHTS tensor {k} differs after load")
            report["init_weights"] = {"path": init_w, "tensors": len(sd), "tied_not_in_file": tied}
            ow.info(f"[hb] continuation: loaded all {len(sd)} tensors from {init_w} (tied: {tied})")
            del sd
            if _rank() == 0:
                with open(os.path.join(self.project_dir, "hb_init_report.json"), "w") as fh:
                    json.dump(report, fh, indent=2)
'''
    s = s.replace(anchor, add + anchor, 1); f.write_text(s); print("EDIT", f.name)

# ---- 3. GR00T pair launcher -------------------------------------------------------------------------------------
write(H / "groot_cont_pair.sh", r'''#!/bin/bash
# 2026-11-14 user: GR00T basket continuation on a20-basket-transfer-pre-reach-trim-expert-v2 (task key basketv2),
# 4000 more steps from the final checkpoint, 2 nodes x 8 GPUs x 32 per GPU, no gradient accumulation = 512 (user rule
# 2026-11-14), full fine-tune, lr 1e-4, warmup 5 %, wd 1e-5, HB aug v2 + A20 proprio (hb_launch.py), checkpoints every
# 500 from step 2000. Weights only (fresh optimizer / LR schedule); the checkpoint's normalization statistics are kept
# (Gr00t processor loaded from the checkpoint, set_statistics without override).
#   nodes 0,1 -> run from-b512 (groot-runs-ft512/basket checkpoint-4000)
#   nodes 2,3 -> run from-b256 (groot-runs-ft4k/basket  checkpoint-4000)
# Output groot-runs-cont/<run>/production.
set -uo pipefail
TASK=basketv2 BS=32 ACCUM=1 STEPS=4000 SAVE=500 KEEP=5 CFG=g1_feedback76_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312
RK=${RANK:?DLC RANK missing}; MASTER0=${MASTER_ADDR:?DLC MASTER_ADDR missing}; [ "${WORLD_SIZE:?}" = 4 ]
case "$RK" in
  0|1) RUN=from-b512 SRC=$G/groot-runs-ft512/basket/production/checkpoint-4000 NR=$RK PORT=29680 ;;
  2|3) RUN=from-b256 SRC=$G/groot-runs-ft4k/basket/production/checkpoint-4000 NR=$((RK - 2)) PORT=29681 ;;
esac
GRUNS=$G/groot-runs-cont; ROOT=$GRUNS/$RUN; OUT=$ROOT/production; LOGD=$ROOT/logs; mkdir -p "$OUT" "$LOGD"
LOGF=$LOGD/production.log; [ "$NR" = 0 ] || LOGF=$LOGD/production-node-$NR.log
exec > >(tee -a "$LOGF") 2>&1
date -u; hostname
if [ -f "$ROOT/production-complete.json" ]; then echo "already complete"; exit 0; fi
[ -f "$SRC/model.safetensors.index.json" ] && [ -f "$SRC/statistics.json" ] || { echo "missing source checkpoint $SRC"; exit 4; }
MF=$ROOT/master-addr
if [ "$RK" = 0 ]; then MASTER=$MASTER0
elif [ "$RK" = 2 ]; then MASTER=$(hostname -I | awk '{print $1}'); echo "$MASTER $(date +%s)" > "$MF"
else
  if [ "$RK" = 1 ]; then MASTER=$MASTER0
  else for i in $(seq 120); do [ -s "$MF" ] && [ $(( $(date +%s) - $(cut -d' ' -f2 "$MF") )) -lt 3600 ] && break; sleep 5; done
       MASTER=$(cut -d' ' -f1 "$MF"); fi
fi
FRAMES=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$G/groot-data/$TASK/hb-dataset-receipt.json")
GB=$((BS * 16)); EFF=$((GB * ACCUM))
echo "GROOT_CONT run=$RUN task=$TASK rank=$RK node_rank=$NR master=$MASTER:$PORT src=$SRC frames=$FRAMES per_gpu=$BS accum=$ACCUM global=$EFF steps=$STEPS save_every=$SAVE keep=$KEEP out=$OUT"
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
  --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate 1e-4 \
  --global_batch_size "$GB" --gradient_accumulation_steps "$ACCUM" \
  --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1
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
  printf '{"task": "basketv2", "dataset": "humanoid-benchmark/a20-basket-transfer-pre-reach-trim-expert-v2@c4df4d40", "frames": %s, "continued_from": "%s", "recipe": "full fine-tune continuation (weights only, fresh optimizer and LR schedule, source normalization statistics kept)", "per_gpu_batch": %s, "gradient_accumulation_steps": %s, "world_size": 16, "global_batch": %s, "max_steps": %s, "save_steps": %s, "save_list": [2000, 2500, 3000, 3500, 4000], "epochs_equivalent": %s}\n' \
    "$FRAMES" "$SRC" "$BS" "$ACCUM" "$EFF" "$STEPS" "$SAVE" "$(python3 -c "print(round($STEPS*$EFF/$FRAMES,2))")" > "$ROOT/production-complete.json"
fi
echo "EXIT $rc"; exit $rc
''')

# ---- 4. Psi-Zero continuation launcher -------------------------------------------------------------------------
write(G / "hb_b512" / "psi0_cont_basketv2.sh", r'''#!/bin/bash
# 2026-11-14 user: Psi-Zero basket continuation on a20-basket-transfer-pre-reach-trim-expert-v2 (task key basketv2),
# 4000 more steps from psi0-runs/basket/aligned ckpt_4000 (weights only, fresh optimizer / warmup / cosine), same
# recipe as the aligned run: 4 nodes x 8 x 16 = 512, HB aug v2 + A20 proprio, source normalization stats kept.
# Output psi0-runs/basketv2/cont-aligned.
set -uo pipefail
TASK=basketv2 NN=4 BS=16 PORT=30741
R=${RANK:?}; MASTER=${MASTER_ADDR:?}
H0=$(dirname "$(realpath "$0")"); G=$(dirname "$H0"); export G
H=$G/hb_psi0; PSI=$G/HumanWAM/third_party/Psi0; ENV=$G/envs/psi0; PY=$ENV/bin/python
SRCRUN=$G/psi0-runs/basket/aligned/train/finetune/hb-basket.hb.flow1000.cosine.lr1.0e-04.b512.gpus32.aligned
export HB_INIT_WEIGHTS=$SRCRUN/checkpoints/ckpt_4000/model.safetensors
export HB_STATS_PATH=$G/psi0-data/basket/meta/stats_psi0.json
ROOT=$G/psi0-runs/$TASK/cont-aligned; LOGD=$ROOT/logs; DEC=$ROOT/decision.json
mkdir -p "$LOGD"
exec > >(tee -a "$LOGD/node-$R.log") 2>&1
date -u; hostname; echo "PSI0_CONT task=$TASK rank=$R master=$MASTER port=$PORT per_gpu=$BS nnodes=$NN global=512 init=$HB_INIT_WEIGHTS stats=$HB_STATS_PATH"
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
export HB_BS=$BS HB_NN=$NN
if [ "$R" = 0 ] && [ ! -s "$DEC" ]; then
  "$PY" - "$TASK" "$DEC" <<'PY'
import json, os, sys
import hb_args as HA
t, out = sys.argv[1], sys.argv[2]
r = HA.receipt(t); d = HA.plan(r["frames"], int(os.environ["HB_BS"]))
assert d["global_batch"] == 512 and d["steps"] == 4000, d
d.update(task=t, robot=r.get("robot"), state_dim=r["state_dim"], action_dim=r["action_dim"], image_keys=r["image_keys"],
         num_nodes=int(os.environ["HB_NN"]), continued_from=os.environ["HB_INIT_WEIGHTS"], stats_path=os.environ["HB_STATS_PATH"],
         dataset="humanoid-benchmark/a20-basket-transfer-pre-reach-trim-expert-v2@c4df4d40",
         note="continuation, weights only; 4 nodes x 8 GPUs x 16 = 512")
json.dump(d, open(out, "w"), indent=2); print("DECISION", d)
PY
fi
for i in $(seq 240); do [ -s "$DEC" ] && break; sleep 5; done
mapfile -t ARGS < <("$PY" "$H/hb_args.py" args "$TASK" --decision "$DEC" --out "$ROOT/train" --timestamp cont-aligned)
[ "${#ARGS[@]}" -gt 50 ] || { echo "hb_args failed"; exit 5; }
printf '%s\n' "${ARGS[@]}" | grep -q -- "--data.transform.field.stat-path=$HB_STATS_PATH" || { echo "stats path not applied"; exit 6; }
[ "$R" != 0 ] || printf '%s\n' "${ARGS[@]}" > "$ROOT/train_args.txt"
export HB_AUG_LOG="$LOGD/aug-node$R"
torchrun --nnodes $NN --node_rank "$R" --nproc_per_node 8 --master_addr "$MASTER" --master_port "$PORT" "$H/hb_train.py" "${ARGS[@]}"
rc=$?
echo "$rc" > "$LOGD/prod-node-$R.exit"
[ "$R" = 0 ] && [ "$rc" = 0 ] && cp "$DEC" "$ROOT/production-complete.json"
echo "EXIT $rc"; exit $rc
''')
print("CONT_SETUP_DONE")
