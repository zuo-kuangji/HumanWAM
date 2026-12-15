"""2026-11-13 04:3x user: new task A1 ground-object pickup (HF humanoid-benchmark/a1-ground-object-pickup-expert-v1 @f47f07e,
100 episodes, G1, aligned with basket-transfer-expert-v1: identical features / modality / fps / cameras ego_view + chest).
Train GR00T, Psi-Zero and Delta Flow on it (not pi0.5 / DiT4DiT / ACT). Queue: before the C6 block.
This script: writes the download, prep and launcher scripts, registers the task in every adapter, adds upload jobs.
    python a1_setup.py $P
"""
import json
import os
import shutil
import sys
from pathlib import Path

P = Path(sys.argv[1]); G = P / "policies-20261109"
REV = "f47f07ee79bc1ca47f802d531fba68b49565f1b6"
DATA = "a1-ground-object-pickup-v1-f47f07e"
TAG = ".bak-a1-20261113"


def edit(path, pairs):
    s = path.read_text(encoding="utf-8")
    bak = path.with_name("." + path.name + TAG)
    if not bak.exists():
        shutil.copy2(path, bak)
    for a, b, n in pairs:
        if s.count(a) != n:
            raise SystemExit(f"{path.name}: anchor found {s.count(a)}x (want {n}): {a[:90]!r}")
        s = s.replace(a, b)
    path.write_text(s, encoding="utf-8")
    print("EDITED", path.name)


def write(path, text, mode=0o755):
    path.write_text(text, encoding="utf-8"); os.chmod(path, mode); print("WROTE", path.relative_to(P))


# ---------------------------------------------------------------- download (data, videos, meta; review extras skipped)
write(G / "dl_a1.py", f'''# 2026-11-13: A1 ground-object pickup (100 episodes) download, review extras/ skipped, HF rate-limit back-off.
import sys, time
from pathlib import Path
from huggingface_hub import snapshot_download
P = sys.argv[1]
tok = Path('/root/.hb-secrets/hf_token').read_text().strip()
repo, rev, out = 'humanoid-benchmark/a1-ground-object-pickup-expert-v1', '{REV}', P + '/{DATA}/data'
for attempt in range(60):
    try:
        snapshot_download(repo, repo_type='dataset', revision=rev, local_dir=out, token=tok, max_workers=4,
                          allow_patterns=['data/*', 'videos/*', 'meta/*', 'README.md', '.gitattributes'])
        print('A1_DONE', out, flush=True); break
    except Exception as e:
        print(time.strftime('%H:%M:%S'), 'retry', attempt, type(e).__name__, str(e)[:120], flush=True); time.sleep(310)
else:
    print('GAVE_UP', flush=True); sys.exit(1)
''', 0o644)

# ---------------------------------------------------------------- task registration
edit(G / "hb_groot/prepare_groot_data.py", [(
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None),  # HF door-pull-expert-v1 @cf3ee9b (A6)\n',
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None),  # HF door-pull-expert-v1 @cf3ee9b (A6)\n'
    f'    "a1": (P / "{DATA}/data", None),  # HF a1-ground-object-pickup-expert-v1 @f47f07e (A1)\n', 1)])
edit(G / "hb_psi0/prepare_data.py", [(
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None, "g1"),',
    f'    "a1": (P / "{DATA}/data", None, "g1"),  # HF a1-ground-object-pickup-expert-v1 @f47f07e (A1)\n'
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None, "g1"),', 1)])
edit(G / "hb_psi0/hb_args.py", [('"a6", "c6t"', '"a6", "a1", "c6t"', 1)])
edit(G / "hb_deltaflow/prepare_deltaflow.py", [(
    "               total_episodes=None, source='door-pull-expert-v1 @cf3ee9b'),\n",
    "               total_episodes=None, source='door-pull-expert-v1 @cf3ee9b'),\n"
    f"    'a1': dict(data=P / '{DATA}/data', old=None, control_hz=50,\n"
    "               total_episodes=None, source='a1-ground-object-pickup-expert-v1 @f47f07e'),\n", 1)])
edit(G / "hb_deltaflow/deltaflow_task.sh", [
    ("  c6) DEFAULT_PORT=30070 ;;\n", "  c6) DEFAULT_PORT=30070 ;;\n  a1) DEFAULT_PORT=30100 ;;\n", 1),
    ("<b6|a3|a7|a18|trolley|basket|a17|b7|a6|c6>", "<b6|a3|a7|a18|trolley|basket|a17|b7|a6|c6|a1>", 1)])
T = P / "hf-sidecar-tools-20261110"
edit(T / "hb_autoupload.py", [(
    '               (HFDATA, dict(a14="a14-unscrew-bulb-expert-v1 @b4390fc"))):\n',
    '               (HFDATA, dict(a14="a14-unscrew-bulb-expert-v1 @b4390fc")),\n'
    '               (TASKDIR, dict(a1="a1-ground-object-pickup")),\n'
    '               (DESC, dict(a1="Walk to a carton on the floor, squat, grasp and lift it with the right hand, stand and '
    'take two steps holding it")),\n'
    '               (TASKNAME, dict(a1="A1 ground object pickup (G1)")),\n'
    '               (HFDATA, dict(a1="a1-ground-object-pickup-expert-v1 @f47f07e"))):\n', 1)])
edit(T / "hb_modelcard.py", [(
    '    "a6-door-pull": ("A6 — pull a door open", "G1"),\n',
    '    "a1-ground-object-pickup": ("A1 — walk to a carton on the floor, squat, pick it up with the right hand and walk '
    'two steps", "G1"),\n'
    '    "a6-door-pull": ("A6 — pull a door open", "G1"),\n', 1)])
J = P / "hf-autoupload/jobs.json"
jobs = json.loads(J.read_text())
for m in ("grootft", "psi0", "deltaflow"):
    if {"model": m, "task": "a1"} not in jobs:
        jobs.append({"model": m, "task": "a1"})
J.write_text(json.dumps(jobs, indent=1) + "\n"); print("JOBS +a1 (grootft, psi0, deltaflow)")

# ---------------------------------------------------------------- GR00T 4-node full fine-tune (same recipe, 4 x 8 x 8 = 256)
S = (G / "hb_groot/groot_single_ft.sh").read_text()
write(G / "hb_groot/groot_quad_ft.sh", r'''#!/bin/bash
# 2026-11-13: GR00T N1.7 FULL fine-tune on all 4 nodes (relay cmd item; G1 tasks), same recipe as groot_single_ft.sh:
#   --tune_llm --tune_visual (nothing frozen), 4000 steps, checkpoints 2000 / 4000, lr 1e-4, warmup 5 %, wd 1e-5,
#   HB augmentation v2 + GR00T A20 proprio (hb_launch.py); global batch 256 = 4 nodes x 8 GPUs x 8.
# Output groot-runs-ft4k/<task> (auto-upload job "grootft"). Usage: groot_quad_ft.sh <task> [per_gpu=8] [port=29640]
set -uo pipefail
TASK=$1 BS=${2:-8} PORT=${3:-29640}
STEPS=4000 SAVE=2000
CFG=g1_feedback76_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm
[[ $TASK = a1[478] ]] && { echo "H2 task: use groot_ft_guard2.sh (single node)"; exit 3; }
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312
NODE=${RANK:?DLC RANK missing}; MASTER=${MASTER_ADDR:?DLC MASTER_ADDR missing}; [ "${WORLD_SIZE:?}" = 4 ]
GRUNS=$G/groot-runs-ft4k; OUT=$GRUNS/$TASK/production; LOGD=$GRUNS/$TASK/logs
mkdir -p "$OUT" "$LOGD"
LOGF=$LOGD/production.log; [ "$NODE" = 0 ] || LOGF=$LOGD/production-node-$NODE.log
exec > >(tee -a "$LOGF") 2>&1
date -u; hostname
if [ -f "$GRUNS/$TASK/production-complete.json" ]; then echo "already complete"; exit 0; fi
FRAMES=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$G/groot-data/$TASK/hb-dataset-receipt.json")
GB=$((BS * 32))
echo "GROOT_QUAD_FT task=$TASK node=$NODE frames=$FRAMES per_gpu=$BS global=$GB steps=$STEPS save=$SAVE full_finetune=1 out=$OUT"
[ "$GB" = 256 ] || { echo "global batch must be 256"; exit 2; }
if ! ldconfig -p | grep -q 'libavutil.so.56'; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    libavcodec58 libavformat58 libavutil56 libswscale5 libswresample3 libavdevice58 libavfilter7
fi
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export LD_LIBRARY_PATH="$ENV/lib/hbstub:${LD_LIBRARY_PATH:-}"
export PATH="$ENV/bin:$PATH" PYTHONPATH="$GR:$H" GROOT_SRC="$GR" HF_HOME="$G/hf-home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HB_AUG_LOG="$LOGD/aug-node-$NODE" HB_PEAK_FILE="$LOGD/peak-production" OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$GR"
"$ENV/bin/torchrun" --nnodes 4 --node_rank "$NODE" --nproc_per_node 8 --master_addr "$MASTER" --master_port "$PORT" \
  "$H/hb_launch.py" \
  --base_model_path "$G/models/groot-n17-base" --dataset_path "$G/groot-data/$TASK" \
  --embodiment_tag NEW_EMBODIMENT --modality_config_path "$H/$CFG" \
  --tune_llm --tune_visual \
  --num_gpus 32 --output_dir "$OUT" --save_steps "$SAVE" --save_total_limit 2 --max_steps "$STEPS" \
  --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate 1e-4 \
  --global_batch_size "$GB" --gradient_accumulation_steps 1 \
  --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1
rc=$?
echo "$rc" > "$LOGD/exit-node-$NODE"
if [ "$rc" = 0 ] && [ "$NODE" = 0 ]; then
  python3 - "$OUT" <<'EOF'
import pathlib, shutil, sys
out = pathlib.Path(sys.argv[1])
ck = sorted((p for p in out.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()), key=lambda p: int(p.name.split("-")[-1]))
for c in ck[:-1]:  # resume state only for the latest checkpoint (weights kept)
    for p in list(c.glob("global_step*")) + list(c.glob("optimizer*.pt")) + list(c.glob("scheduler.pt")) + list(c.glob("rng_state*.pth")) + list(c.glob("latest")) + list(c.glob("zero_to_fp32.py")):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    print("resume state dropped:", c.name)
EOF
  printf '{"task": "%s", "frames": %s, "recipe": "full fine-tune (tune_llm, tune_visual, projector, diffusion, vlln), fixed steps", "per_gpu_batch": %s, "gradient_accumulation_steps": 1, "world_size": 32, "global_batch": %s, "max_steps": %s, "save_steps": %s, "epochs_equivalent": %s}\n' \
    "$TASK" "$FRAMES" "$BS" "$GB" "$STEPS" "$SAVE" "$(python3 -c "print(round($STEPS*$GB/$FRAMES,2))")" > "$GRUNS/$TASK/production-complete.json"
fi
echo "EXIT $rc"; exit $rc
''')
write(G / "hb_groot/groot_quad_a1.sh", '#!/bin/bash\n# Relay cmd item (2026-11-13): GR00T A1 full fine-tune on all 4 nodes (4 x 8 x 8 = 256, 4000 steps).\n'
      'exec bash "$(dirname "$(realpath "$0")")/groot_quad_ft.sh" a1 8 29640\n')
write(G / "hb_b512/psi0_quad_a1.sh", '#!/bin/bash\n# Relay cmd item (2026-11-13): Psi-Zero A1 on all 4 nodes, 4 x 8 x 16 = 512, 4000 steps, GR00T-A20-aligned augmentation.\n'
      'G=$(dirname "$(dirname "$(realpath "$0")")")\nexec bash "$G/hb_b512/psi0_multi.sh" a1 4 "$RANK" "$MASTER_ADDR" 30750 16\n')
write(G / "hb_deltaflow/deltaflow_a1.sh", '#!/bin/bash\n# hb_relay `cmd` item for the Delta-flow A1 run (8000 steps; cmd items cannot pass arguments).\n'
      'exec bash "$(dirname "$(realpath "$0")")/deltaflow_task.sh" a1\n')

# ---------------------------------------------------------------- CPU preparation after the download (niced, serial)
write(G / "a1_prep_20261113.sh", f'''#!/bin/bash
# 2026-11-13: download + prepare + CPU-verify A1 for GR00T, Psi-Zero and Delta Flow (niced; master also trains).
P={P}
G=$P/policies-20261109
L=$G/a1-20261113
mkdir -p $L
exec >> $L/prep.log 2>&1
echo "$(date) start"
$G/envs/psi0/bin/python $G/dl_a1.py $P > $P/dl-a1-20261113.log 2>&1
grep -q A1_DONE $P/dl-a1-20261113.log || {{ echo DOWNLOAD_FAILED; exit 1; }}
echo "$(date) download done"
(E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 python prepare_groot_data.py a1 > $L/groot-prepare.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 python verify_groot_cpu.py $G/groot-data/a1 > $L/groot-verify.log 2>&1) && echo "GROOT_OK" || echo "GROOT_FAILED"
(env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force a1 > $L/psi0-prepare.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task a1 > $L/psi0-verify.log 2>&1) && echo "PSI0_OK" || echo "PSI0_FAILED"
(cd $G/hb_deltaflow && nice -n 19 $P/venv/bin/python prepare_deltaflow.py a1 > $L/deltaflow-prepare.log 2>&1) && echo "DF_OK" || echo "DF_FAILED"
echo "$(date) ALL_DONE"
''')
print("A1_SETUP_DONE")
