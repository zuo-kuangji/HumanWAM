"""2026-11-14 18:2x user: re-train A18 pour water and A17 unscrew bottle (H2) on GR00T, Psi-Zero and Delta Flow with the
first version's TWO cameras (head + chest, no wrist) and the CURRENT default recipes. New task keys a18c2 / a17c2 (same
source data as a18 / a17). Never gradient accumulation (user rule). Queue: GR00T pair right after the GR00T a7v2/b8
pair; Psi-Zero after Psi-Zero b8; Delta Flow replaces the 3-camera a18 / a17 items.
    python h2c2_setup.py $P
"""
import json, os, shutil, sys
from pathlib import Path

P = Path(sys.argv[1]); G = P / "policies-20261109"
TAG = ".bak-h2c2-20261114"


def edit(path, pairs, guard):
    s = path.read_text(encoding="utf-8")
    if guard in s:
        print("SKIP (already)", path.name); return
    bak = path.with_name("." + path.name + TAG)
    if not bak.exists():
        shutil.copy2(path, bak)
    for a, b, n in pairs:
        if s.count(a) != n:
            raise SystemExit(f"{path.name}: anchor found {s.count(a)}x (want {n}): {a[:90]!r}")
        s = s.replace(a, b)
    if path.suffix == ".py":
        compile(s, str(path), "exec")
    path.write_text(s, encoding="utf-8")
    print("EDITED", path.name)


def write(path, text, mode=0o755):
    path.write_text(text, encoding="utf-8"); os.chmod(path, mode); print("WROTE", path.relative_to(P))


A18 = 'P / "a18-h2-dataset-audit-8e956a10/dataset"'
A17 = 'P / "a17-unscrew-bottle-v1-407e6e2/data"'
# ------------------------------------------------------------------ GR00T data views
edit(G / "hb_groot/prepare_groot_data.py", [
    ('    "a14": (P / "a14-unscrew-bulb-v1-b4390fc/data", None),',
     f'    "a18c2": ({A18}, None),  # A18, 2 cameras head + chest (user 2026-11-14 18:2x)\n'
     f'    "a17c2": ({A17}, None),  # A17, 2 cameras head + chest (user 2026-11-14 18:2x)\n'
     '    "a14": (P / "a14-unscrew-bulb-v1-b4390fc/data", None),', 1),
    ('CONFIG = {"a18": "h2w3_body31_hand44_h16.py", "a17": "h2w3_body31_hand44_h16.py", "a14": "h2w3_body31_hand44_h16.py"}',
     'CONFIG = {"a18": "h2w3_body31_hand44_h16.py", "a17": "h2w3_body31_hand44_h16.py", "a14": "h2w3_body31_hand44_h16.py",\n'
     '          "a18c2": "h2_body31_hand44_h16.py", "a17c2": "h2_body31_hand44_h16.py"}', 1),
    ('CAMS = {"a18": ("head", "chest", "wrist"), "a17": ("head", "chest", "wrist"), "a14": ("head", "chest", "wrist")}',
     'CAMS = {"a18": ("head", "chest", "wrist"), "a17": ("head", "chest", "wrist"), "a14": ("head", "chest", "wrist"),\n'
     '        "a18c2": ("head", "chest"), "a17c2": ("head", "chest")}  # 2026-11-14: 2-camera re-train (user)', 1)],
    '"a18c2"')
edit(G / "hb_groot/verify_groot_cpu.py", [
    ('if view.name in ("a14", "a18", "a17"):  # every H2 task: 3 cameras head + chest + wrist (user 2026-11-12)\n',
     'if view.name in ("a18c2", "a17c2"):  # 2026-11-14: H2 2-camera re-train (head + chest)\n'
     '    import h2_body31_hand44_h16 as C  # noqa: E402\n'
     '    cfg = next(v for k, v in vars(C).items() if isinstance(v, dict) and "video" in v)\n'
     'elif view.name in ("a14", "a18", "a17"):  # every H2 task: 3 cameras head + chest + wrist (user 2026-11-12)\n', 1)],
    '"a18c2"')
# ------------------------------------------------------------------ Psi-Zero data views
edit(G / "hb_psi0/prepare_data.py", [
    ('    "a18": (P / "a18-h2-dataset-audit-8e956a10/dataset", None, "h2"),',
     '    "a18": (P / "a18-h2-dataset-audit-8e956a10/dataset", None, "h2"),\n'
     '    "a18c2": (P / "a18-h2-dataset-audit-8e956a10/dataset", None, "h2"),  # 2 cameras head + chest (prepare with --cams head,chest)\n'
     '    "a17c2": (P / "a17-unscrew-bottle-v1-407e6e2/data", None, "h2"),  # 2 cameras head + chest (prepare with --cams head,chest)', 1)],
    '"a18c2"')
edit(G / "hb_psi0/hb_args.py", [('"a7v2", "b8")', '"a7v2", "b8", "a18c2", "a17c2")', 1)], '"a18c2"')
# ------------------------------------------------------------------ Delta Flow (2-camera H2 code tree HumanWAM-h2)
edit(G / "hb_deltaflow/prepare_deltaflow_h2.py", [
    ("         'a17': dict(data=P / 'a17-unscrew-bottle-v1-407e6e2' / 'data', frames=115333, qwen='compute',\n",
     "         'a18c2': dict(data=P / 'a18-h2-dataset-audit-8e956a10' / 'dataset', frames=72752, qwen='copy',\n"
     "                       source='a18 H2 pour water (audited 8e956a10), 2 cameras head + chest (2026-11-14)'),\n"
     "         'a17c2': dict(data=P / 'a17-unscrew-bottle-v1-407e6e2' / 'data', frames=115333, qwen='compute',\n"
     "                       source='a17-unscrew-bottle-expert-v1 @407e6e2, 2 cameras head + chest (2026-11-14)'),\n"
     "         'a17': dict(data=P / 'a17-unscrew-bottle-v1-407e6e2' / 'data', frames=115333, qwen='compute',\n", 1)],
    "'a18c2'")
edit(G / "hb_deltaflow/deltaflow_task.sh", [
    ("  b8) DEFAULT_PORT=30220 ;;\n", "  b8) DEFAULT_PORT=30220 ;;\n  a18c2) DEFAULT_PORT=30250 ;;\n  a17c2) DEFAULT_PORT=30280 ;;\n", 1)],
    "a18c2)")
edit(G / "hb_deltaflow/deltaflow_attempt.sh", [
    ('case "$(basename "$R")" in a18|a17) C=', 'case "$(basename "$R")" in a18|a17|a18c2|a17c2) C=', 1)], "a18c2")
for t in ("a18c2", "a17c2"):
    write(G / f"hb_deltaflow/deltaflow_{t}.sh", f'#!/bin/bash\n# hb_relay cmd item (2026-11-14 user): Delta-flow {t[:3]} H2 with 2 cameras (head + chest), 8000 steps, 256 = 32 x 8, no accumulation.\n'
          f'exec bash "$(dirname "$(realpath "$0")")/deltaflow_task.sh" {t}\n')
# ------------------------------------------------------------------ GR00T launcher (H2 copy of groot_pair2x32.sh)
src = (G / "hb_groot/groot_pair2x32.sh").read_text()
a = 'GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=g1_feedback76_h16.py\nexport HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm\n'
assert src.count(a) == 1
h2 = src.replace(a, 'GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=h2_body31_hand44_h16.py\n'
                    'export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm,head\n')
h2 = h2.replace("# Relay cmd helper (2026-11-14 user rule):", "# H2 2-camera (head + chest) copy of groot_pair2x32.sh (2026-11-14 18:2x user). Relay cmd helper (2026-11-14 user rule):", 1)
write(G / "hb_groot/groot_pair2x32_h2.sh", h2)
write(G / "hb_groot/groot_pair_a18c2_a17c2.sh", '#!/bin/bash\n# Relay cmd item (2026-11-14 18:2x user): GR00T A18 (nodes 0,1) + A17 (nodes 2,3), H2 2 cameras head + chest,\n'
      '# 512 = 2 nodes x 8 x 32 each, no accumulation. Fallback if per-GPU 32 does not fit: groot_quad16_h2.sh (4 x 8 x 16).\n'
      'exec bash "$(dirname "$(realpath "$0")")/groot_pair2x32_h2.sh" a18c2 a17c2 29688 29690\n')
# fallback (NOT queued): 4 nodes x 8 x 16 = 512, no accumulation, same recipe
q16 = (G / "hb_groot/groot_pair2x32_h2.sh").read_text()
write(G / "hb_groot/groot_quad16_h2.sh", '''#!/bin/bash
# FALLBACK (user 2026-11-14 18:2x): GR00T H2 2-camera task on all 4 nodes, 512 = 4 x 8 x 16, no accumulation, same recipe
# as groot_pair2x32_h2.sh. Use only if per-GPU 32 does not fit.   groot_quad16_h2.sh <a18c2|a17c2> <port>
set -uo pipefail
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=h2_body31_hand44_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm,head
NODE=${RANK:?}; MASTER=${MASTER_ADDR:?}; [ "${WORLD_SIZE:?}" = 4 ]
TASK=$1 PORT=$2 BS=16 ACCUM=1 SAVE=500 STEPS=4000 LR=1e-4 KEEP=5 SAVE_LIST="[2000, 2500, 3000, 3500, 4000]" SRC=$G/models/groot-n17-base
ROOT=$G/groot-runs-2x32/$TASK; OUT=$ROOT/production; LOGD=$ROOT/logs; mkdir -p "$OUT" "$LOGD"
LOGF=$LOGD/production.log; [ "$NODE" = 0 ] || LOGF=$LOGD/production-node-$NODE.log
exec > >(tee -a "$LOGF") 2>&1
date -u; hostname
if [ -f "$ROOT/production-complete.json" ]; then echo "already complete"; exit 0; fi
REC=$G/groot-data/$TASK/hb-dataset-receipt.json; [ -f "$REC" ] || { echo "dataset $TASK not prepared"; exit 3; }
FRAMES=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["frames"])' "$REC")
GB=$((BS * 32)); [ "$GB" = 512 ] || exit 2
echo "GROOT_QUAD16_H2 task=$TASK node=$NODE frames=$FRAMES per_gpu=$BS accum=1 global=$GB steps=$STEPS"
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset $(compgen -e | grep -E '^PET_') NPROC_PER_NODE WORLD_SIZE_WITH_STANDBY TORCHELASTIC_RUN_ID
export LD_LIBRARY_PATH="$ENV/lib/hbstub:${LD_LIBRARY_PATH:-}"
export PATH="$ENV/bin:$PATH" PYTHONPATH="$GR:$H" GROOT_SRC="$GR" HF_HOME="$G/hf-home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HB_AUG_LOG="$LOGD/aug-node-$NODE" HB_PEAK_FILE="$LOGD/peak-production-n$NODE" OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export NCCL_SOCKET_IFNAME=eth GLOO_SOCKET_IFNAME=eth0 NCCL_DEBUG=WARN CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$GR"
"$ENV/bin/torchrun" --nnodes 4 --node_rank "$NODE" --nproc_per_node 8 --master_addr "$MASTER" --master_port "$PORT" \\
  "$H/hb_launch.py" --base_model_path "$SRC" --dataset_path "$G/groot-data/$TASK" \\
  --embodiment_tag NEW_EMBODIMENT --modality_config_path "$H/$CFG" --tune_llm --tune_visual \\
  --num_gpus 32 --output_dir "$OUT" --save_steps "$SAVE" --save_total_limit "$KEEP" --max_steps "$STEPS" \\
  --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate "$LR" --global_batch_size "$GB" --gradient_accumulation_steps 1 \\
  --dataloader_num_workers 8 --shard_size 1024 --num_shards_per_epoch 100000 --episode_sampling_rate 0.1
rc=$?
echo "$rc" > "$LOGD/exit-node-$NODE"
if [ "$rc" = 0 ] && [ "$NODE" = 0 ]; then
  python3 - "$ROOT/production-complete.json" <<EOF
import json, sys
d = {"task": "$TASK", "frames": $FRAMES, "source": "$SRC", "recipe": "full fine-tune, fixed steps, 4 nodes x 8 x 16, no accumulation (fallback)",
     "per_gpu_batch": $BS, "gradient_accumulation_steps": 1, "num_nodes": 4, "world_size": 32, "global_batch": $GB,
     "max_steps": $STEPS, "learning_rate": $LR, "warmup_ratio": 0.05, "save_steps": $SAVE, "save_list": $SAVE_LIST,
     "epochs_equivalent": round($STEPS * $GB / $FRAMES, 2)}
json.dump(d, open(sys.argv[1], "w"), indent=1)
EOF
fi
echo "EXIT $rc"; exit $rc
''')
for t, port in (("a18c2", 30820), ("a17c2", 30830)):
    write(G / f"hb_b512/psi0_quad_{t}.sh", f'#!/bin/bash\n# Relay cmd item (2026-11-14 18:2x user): Psi-Zero {t[:3]} H2 2 cameras (head + chest), 4 x 8 x 16 = 512, 4000 steps, aligned augmentation.\n'
          'G=$(dirname "$(dirname "$(realpath "$0")")")\n'
          f'exec bash "$G/hb_b512/psi0_multi.sh" {t} 4 "$RANK" "$MASTER_ADDR" {port} 16\n')
# ------------------------------------------------------------------ prep script
write(G / "h2c2_prep_20261114.sh", f'''#!/bin/bash
# 2026-11-14: A18 / A17 2-camera (head + chest) views for GR00T, Psi-Zero, Delta Flow + CPU checks (niced).
P={P}
G=$P/policies-20261109
L=$G/h2c2-20261114
mkdir -p $L
exec >> $L/prep.log 2>&1
echo "$(date) start"
for t in a18c2 a17c2; do
  (E=$G/envs/groot-py312; GR=$G/HumanWAM/third_party/Isaac-GR00T; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$GR:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GROOT_SRC=$GR HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm,head; cd $G/hb_groot && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python prepare_groot_data.py $t > $L/groot-prepare-$t.log 2>&1 && cd $GR && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python $G/hb_groot/verify_groot_cpu.py $G/groot-data/$t > $L/groot-verify-$t.log 2>&1) && echo "GROOT_OK $t" || echo "GROOT_FAILED $t"
done
for t in a18c2 a17c2; do
  (env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --cams head,chest --force $t > $L/psi0-prepare-$t.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $t > $L/psi0-verify-$t.log 2>&1) && echo "PSI0_OK $t" || echo "PSI0_FAILED $t"
done
(cd $G/hb_deltaflow && nice -n 15 $P/venv/bin/python prepare_deltaflow_h2.py a18c2 a17c2 > $L/deltaflow-prepare.log 2>&1) && echo "DF_OK" || echo "DF_FAILED"
echo "$(date) ALL_DONE"
''')

# ------------------------------------------------------------------ queue
q = G / "relay/queue.txt"
s = q.read_text()
if "groot_pair_a18c2_a17c2.sh" not in s:
    shutil.copy2(q, q.with_name(q.name + TAG))
    L = s.splitlines()
    items = [i for i, l in enumerate(L) if l.strip() and not l.lstrip().startswith("#")]
    pos = [int((G / f"relay/pos-node-{n}").read_text()) for n in range(4)]
    first = items[max(pos) + 1]

    def idx(suffix):
        hits = [i for i, l in enumerate(L) if l.startswith("cmd ") and l.endswith(suffix)]
        assert len(hits) == 1, (suffix, hits)
        return hits[0]
    i = idx("hb_groot/groot_pair_a7v2_b8.sh"); assert i >= first, "GR00T a7v2/b8 already read"
    L[i + 1:i + 1] = ["# 2026-11-14 18:2x user: A18 / A17 re-train with 2 cameras (head + chest, no wrist), current default recipes, never gradient accumulation",
                      f"cmd {G}/hb_groot/groot_pair_a18c2_a17c2.sh"]
    i = idx("hb_b512/psi0_quad_b8.sh")
    L[i + 1:i + 1] = [f"cmd {G}/hb_b512/psi0_quad_a18c2.sh", f"cmd {G}/hb_b512/psi0_quad_a17c2.sh"]
    for old, new in (("deltaflow_a18.sh", "deltaflow_a18c2.sh"), ("deltaflow_a17.sh", "deltaflow_a17c2.sh")):
        i = idx("hb_deltaflow/" + old); assert i >= first
        L[i] = "# replaced 2026-11-14 18:2x user (2 cameras, no wrist): " + L[i]
        L.insert(i + 1, f"cmd {G}/hb_deltaflow/{new}")
    q.write_text("\n".join(L) + "\n"); print("QUEUE_EDITED")
    items = [l for l in L if l.strip() and not l.lstrip().startswith("#")]
    for k in range(max(pos), len(items)):
        print(k, items[k].rsplit("/", 1)[-1])

# ------------------------------------------------------------------ auto-upload
T = P / "hf-sidecar-tools-20261110"
f = T / "hb_autoupload.py"; s = f.read_text()
if "a18c2=" not in s:
    shutil.copy2(f, f.with_name("." + f.name + TAG))
    add = '''
# 2026-11-14 18:2x user: A18 / A17 2-camera re-train (head + chest) -> same task folders as A18 / A17, new subfolders
for _d, _v in ((TASKDIR, dict(a18c2=TASKDIR["a18"], a17c2=TASKDIR["a17"])),
               (DESC, dict(a18c2=DESC["a18"] + " (cameras head + chest)", a17c2=DESC["a17"] + " (cameras head + chest)")),
               (TASKNAME, dict(a18c2=TASKNAME["a18"] + ", 2 cameras", a17c2=TASKNAME["a17"] + ", 2 cameras")),
               (HFDATA, dict(a18c2=HFDATA["a18"], a17c2=HFDATA["a17"])),
               (ROBOT, dict(a18c2="H2 (Sharpa hands)", a17c2="H2 (Sharpa hands)"))):
    for _k, _x in _v.items():
        _d.setdefault(_k, _x)
SUBDIR.update({("groot2x32", "a18c2"): "b512", ("groot2x32", "a17c2"): "b512",
               ("psi0", "a18c2"): "b512-2cam", ("psi0", "a17c2"): "b512-2cam"})

'''
    anchor = "\ndef main():"
    assert s.count(anchor) == 1
    s = s.replace(anchor, add + anchor)
    compile(s, str(f), "exec"); f.write_text(s); print("AU_PATCHED")
J = P / "hf-autoupload/jobs.json"
jobs = json.loads(J.read_text())
shutil.copy2(J, J.with_name("." + J.name + TAG))
for m in ("groot2x32", "psi0", "deltaflow"):
    for t in ("a18c2", "a17c2"):
        if {"model": m, "task": t} not in jobs:
            jobs.append({"model": m, "task": t})
J.write_text(json.dumps(jobs, indent=1) + "\n"); print("JOBS", len(jobs))
