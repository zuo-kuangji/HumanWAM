"""2026-11-14 17:xx user: new datasets A7 cabinet close v2 (humanoid-benchmark/a7-cabinet-close-expert-v2 @aecf070,
100 episodes) and B8 table wipe v1 (humanoid-benchmark/b8-table-wipe-expert-v1 @3b2e618, 100 episodes), G1, ego_view +
chest. Train GR00T (512 = 2 nodes x 8 x 32, no accumulation, the two tasks in parallel), Psi-Zero (4 x 8 x 16 = 512) and
Delta Flow (256, 8000 steps). Queue by model priority: GR00T pair right after the running item, Psi-Zero after the
Psi-Zero basket continuation, Delta Flow after Delta Flow B7 (before the C6 block).
    python a7v2_b8_setup.py $P
"""
import json, os, shutil, sys
from pathlib import Path

P = Path(sys.argv[1]); G = P / "policies-20261109"
TAG = ".bak-a7v2b8-20261114"
A7, B8 = "a7-cabinet-close-v2-aecf070", "b8-table-wipe-v1-3b2e618"


def edit(path, pairs):
    s = path.read_text(encoding="utf-8")
    if any(x in s for x in ('"a7v2"', "'a7v2'", "a7v2)")):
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


# ------------------------------------------------------------------ task registration
edit(G / "hb_groot/prepare_groot_data.py", [(
    '    "b7greenv2": (P / "b7-green-clothes-hamper-v2-c12757e/data", None),',
    f'    "a7v2": (P / "{A7}/data", None),  # HF a7-cabinet-close-expert-v2 @aecf070, 100 episodes (user 2026-11-14)\n'
    f'    "b8": (P / "{B8}/data", None),  # HF b8-table-wipe-expert-v1 @3b2e618, 100 episodes (user 2026-11-14)\n'
    '    "b7greenv2": (P / "b7-green-clothes-hamper-v2-c12757e/data", None),', 1)])
edit(G / "hb_psi0/prepare_data.py", [(
    '    "a1": (P / "a1-ground-object-pickup-v1-f47f07e/data", None, "g1"),',
    f'    "a7v2": (P / "{A7}/data", None, "g1"),  # HF a7-cabinet-close-expert-v2 @aecf070 (user 2026-11-14)\n'
    f'    "b8": (P / "{B8}/data", None, "g1"),  # HF b8-table-wipe-expert-v1 @3b2e618 (user 2026-11-14)\n'
    '    "a1": (P / "a1-ground-object-pickup-v1-f47f07e/data", None, "g1"),', 1)])
edit(G / "hb_psi0/hb_args.py", [('"c6", "a14")', '"c6", "a14", "a7v2", "b8")', 1)])
edit(G / "hb_deltaflow/prepare_deltaflow.py", [(
    "                     source='a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40'),\n",
    "                     source='a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40'),\n"
    f"    'a7v2': dict(data=P / '{A7}/data', old=None, control_hz=50, total_episodes=None,\n"
    "                 source='a7-cabinet-close-expert-v2 @aecf070'),\n"
    f"    'b8': dict(data=P / '{B8}/data', old=None, control_hz=50, total_episodes=None,\n"
    "               source='b8-table-wipe-expert-v1 @3b2e618'),\n", 1)])
edit(G / "hb_deltaflow/deltaflow_task.sh", [
    ("  basketv2) DEFAULT_PORT=30160 ;;\n",
     "  basketv2) DEFAULT_PORT=30160 ;;\n  a7v2) DEFAULT_PORT=30190 ;;\n  b8) DEFAULT_PORT=30220 ;;\n", 1)])

# ------------------------------------------------------------------ launchers
H = G / "hb_groot"
write(H / "groot_pair2x32.sh", r'''#!/bin/bash
# Relay cmd helper (2026-11-14 user rule): two GR00T trainings in parallel, each global batch 512 = 2 nodes x 8 GPUs x 32
# per GPU, NO gradient accumulation, full fine-tune from the GR00T N1.7 base, 4000 steps, lr 1e-4, warmup 5 %,
# wd 1e-5, checkpoints 2000..4000 every 500, HB aug v2 + A20 proprio (hb_launch.py).
#   groot_pair2x32.sh <task for nodes 0,1> <task for nodes 2,3> <port A> <port B>
# Waits (up to 3 h) for groot-data/<task>. Output groot-runs-2x32/<task> (auto-upload job groot2x32 -> groot/<task dir>/b512/).
set -uo pipefail
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H")
GR=$G/HumanWAM/third_party/Isaac-GR00T; ENV=$G/envs/groot-py312; CFG=g1_feedback76_h16.py
export HB_BODY_STATE_KEYS=left_leg,right_leg,waist,left_arm,right_arm
RK=${RANK:?DLC RANK missing}; MASTER0=${MASTER_ADDR:?DLC MASTER_ADDR missing}; [ "${WORLD_SIZE:?}" = 4 ]
BS=32 ACCUM=1 SAVE=500 STEPS=4000 LR=1e-4 KEEP=5 SAVE_LIST="[2000, 2500, 3000, 3500, 4000]" SRC=$G/models/groot-n17-base
case "$RK" in
  0|1) TASK=$1 NR=$RK PORT=$3 ;;
  2|3) TASK=$2 NR=$((RK - 2)) PORT=$4 ;;
esac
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
''')
write(H / "groot_pair_a7v2_b8.sh", '#!/bin/bash\n# Relay cmd item (2026-11-14 user): GR00T A7 v2 (nodes 0,1) + B8 (nodes 2,3), 2 x (2 x 8 x 32) = 512 each.\n'
      'exec bash "$(dirname "$(realpath "$0")")/groot_pair2x32.sh" a7v2 b8 29684 29686\n')
for t, port in (("a7v2", 30800), ("b8", 30810)):
    write(G / f"hb_b512/psi0_quad_{t}.sh", f'#!/bin/bash\n# Relay cmd item (2026-11-14 user): Psi-Zero {t} on all 4 nodes, 4 x 8 x 16 = 512, 4000 steps, GR00T-A20-aligned augmentation.\n'
          'G=$(dirname "$(dirname "$(realpath "$0")")")\n'
          f'exec bash "$G/hb_b512/psi0_multi.sh" {t} 4 "$RANK" "$MASTER_ADDR" {port} 16\n')
    write(G / f"hb_deltaflow/deltaflow_{t}.sh", f'#!/bin/bash\n# hb_relay cmd item: Delta-flow {t} (2026-11-14 user), 8000 steps, global 256.\n'
          f'exec bash "$(dirname "$(realpath "$0")")/deltaflow_task.sh" {t}\n')

# ------------------------------------------------------------------ prep script
write(G / "a7v2_b8_prep_20261114.sh", f'''#!/bin/bash
# 2026-11-14: wait for the download, SHA-check, then prepare + CPU-verify A7 v2 and B8 for GR00T, Psi-Zero, Delta Flow.
P={P}
G=$P/policies-20261109
L=$G/a7v2-b8-20261114
mkdir -p $L
exec >> $L/prep.log 2>&1
echo "$(date) start"
until grep -q -e ALL_DONE -e GAVE_UP $P/dl-a7v2-b8-20261114.log; do sleep 20; done
grep -q ALL_DONE $P/dl-a7v2-b8-20261114.log || {{ echo DOWNLOAD_FAILED; exit 1; }}
echo "$(date) download done"
python3 $G/a7v2_b8_check.py $P > $L/check.log 2>&1 && echo CHECK_OK || {{ echo CHECK_FAILED; exit 2; }}
for t in a7v2 b8; do
  (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python prepare_groot_data.py $t > $L/groot-prepare-$t.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 10 python verify_groot_cpu.py $G/groot-data/$t > $L/groot-verify-$t.log 2>&1) && echo "GROOT_OK $t" || echo "GROOT_FAILED $t"
done
for t in a7v2 b8; do
  (env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force $t > $L/psi0-prepare-$t.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $t > $L/psi0-verify-$t.log 2>&1) && echo "PSI0_OK $t" || echo "PSI0_FAILED $t"
done
(cd $G/hb_deltaflow && nice -n 15 $P/venv/bin/python prepare_deltaflow.py a7v2 b8 > $L/deltaflow-prepare.log 2>&1) && echo "DF_OK" || echo "DF_FAILED"
echo "$(date) ALL_DONE"
''')
write(G / "a7v2_b8_check.py", '''"""SHA-256 of every downloaded data/videos/meta file against the dataset's own manifest; features / fps / cameras
identical to the alignment standard basket-transfer-expert-v1 (b0ff522)."""
import hashlib, json, sys
from pathlib import Path
P = Path(sys.argv[1])
ref = json.load(open(P / "basket-current-dynamics-100-v21-b0ff522/data/meta/info.json"))
bad = 0
for name in ("a7-cabinet-close-v2-aecf070", "b8-table-wipe-v1-3b2e618"):
    d = P / name / "data"
    man = {}
    if (d / "SHA256SUMS.txt").is_file():
        for line in (d / "SHA256SUMS.txt").read_text().splitlines():
            if line.strip():
                h, p = line.split(None, 1); man[p.strip().lstrip("*").lstrip("./")] = h
    for cand in ("meta/payload_sha256.json", "meta/sha256.json", "meta/checksums.json"):
        if not man and (d / cand).is_file():
            m = json.load(open(d / cand)); m = m.get("files", m)
            man = {k: (v["sha256"] if isinstance(v, dict) else v) for k, v in m.items()}
    ok = miss = mism = 0; checked = 0
    for p, h in man.items():
        if not p.startswith(("data/", "videos/", "meta/")):
            continue
        f = d / p
        if not f.is_file():
            miss += 1; continue
        checked += 1
        if hashlib.sha256(f.read_bytes()).hexdigest() == h: ok += 1
        else: mism += 1; print("MISMATCH", name, p)
    info = json.load(open(d / "meta/info.json"))
    same_feat = {k: (v.get("dtype"), v.get("shape")) for k, v in info["features"].items()} == \\
                {k: (v.get("dtype"), v.get("shape")) for k, v in ref["features"].items()}
    print(name, "manifest entries", len(man), "checked", checked, "ok", ok, "mismatch", mism, "missing", miss,
          "| episodes", info["total_episodes"], "frames", info["total_frames"], "fps", info["fps"],
          "| features identical to basket:", same_feat)
    if not same_feat:
        a, b = set(info["features"]), set(ref["features"])
        print("  only here:", sorted(a - b), "only basket:", sorted(b - a),
              "shape diffs:", [k for k in a & b if info["features"][k].get("shape") != ref["features"][k].get("shape")])
    if mism or miss or not man or info["total_episodes"] != 100 or info["fps"] != 30:
        bad += 1
sys.exit(1 if bad else 0)
''', 0o644)

# ------------------------------------------------------------------ queue
q = G / "relay/queue.txt"
s = q.read_text()
if "groot_pair_a7v2_b8.sh" not in s:
    shutil.copy2(q, q.with_name(q.name + TAG))
    L = s.splitlines()
    def idx(suffix):
        hits = [i for i, l in enumerate(L) if l.startswith("cmd ") and l.endswith(suffix)]
        assert hits, suffix
        return hits[-1]
    items = [i for i, l in enumerate(L) if l.strip() and not l.lstrip().startswith("#")]
    pos = [int((G / f"relay/pos-node-{n}").read_text()) for n in range(4)]
    cur = items[max(pos)]
    i = idx("hb_groot/groot_cont_b512_green2.sh"); assert i <= cur, (i, cur)
    L[i + 1:i + 1] = ["# 2026-11-14 17:xx user: new tasks A7 cabinet close v2 (a7v2) + B8 table wipe (b8), GR00T / Psi-Zero / Delta Flow; GR00T pair first (2 x 2-node 512)",
                      f"cmd {G}/hb_groot/groot_pair_a7v2_b8.sh"]
    i = idx("hb_b512/psi0_cont_basketv2.sh")
    L[i + 1:i + 1] = [f"cmd {G}/hb_b512/psi0_quad_a7v2.sh", f"cmd {G}/hb_b512/psi0_quad_b8.sh"]
    i = idx("hb_deltaflow/deltaflow_b7.sh")
    L[i + 1:i + 1] = [f"cmd {G}/hb_deltaflow/deltaflow_a7v2.sh", f"cmd {G}/hb_deltaflow/deltaflow_b8.sh"]
    q.write_text("\n".join(L) + "\n"); print("QUEUE_EDITED")

# ------------------------------------------------------------------ auto-upload
T = P / "hf-sidecar-tools-20261110"
f = T / "hb_autoupload.py"; s = f.read_text()
if "collect_groot2x32_task" not in s:
    shutil.copy2(f, f.with_name("." + f.name + TAG))
    add = '''
# 2026-11-14 17:xx user: A7 cabinet close v2 + B8 table wipe (GR00T 2x32 pair, Psi-Zero, Delta Flow)
for _d, _v in ((TASKDIR, dict(a7v2="a7-cabinet-close-v2", b8="b8-table-wipe")),
               (DESC, dict(a7v2="Close the open cabinet door with the right hand, then withdraw",
                           b8="Wipe the tabletop with a flat block held in the right hand, then set the block down")),
               (TASKNAME, dict(a7v2="A7 close cabinet door v2 (G1)", b8="B8 table wipe (G1)")),
               (HFDATA, dict(a7v2="a7-cabinet-close-expert-v2 @aecf070", b8="b8-table-wipe-expert-v1 @3b2e618")),
               (ROBOT, dict(a7v2="Unitree G1", b8="Unitree G1"))):
    for _k, _x in _v.items():
        _d.setdefault(_k, _x)
SUBDIR.update({("groot2x32", "a7v2"): "b512", ("groot2x32", "b8"): "b512"})
_collect_groot2x32_green = collect_groot2x32


def collect_groot2x32_task(task):
    if task == "b7green":
        return _collect_groot2x32_green(task)
    run = G / "groot-runs-2x32" / task
    if not (run / "production-complete.json").is_file():
        return None
    plan = rd(run / "production-complete.json")
    c = collect_groot_from(run, dict(plan, save_steps=plan["save_list"][0]))
    keep = set(c["eps"][-1]["files"])
    c["eps"] = [dict(epoch=None, step=st, name=f"step-{st:06d}",
                     files={k: run / "production" / f"checkpoint-{st}" / k for k in keep
                            if (run / "production" / f"checkpoint-{st}" / k).is_file()}) for st in plan["save_list"]]
    c["proto"].update(epochs=None, epochs_equivalent=plan.get("epochs_equivalent"), recipe=plan.get("recipe"),
                      save_steps=plan["save_list"], gradient_accumulation_steps=plan.get("gradient_accumulation_steps"),
                      num_nodes=plan.get("num_nodes"), training_data=HFDATA.get(task), frames=plan.get("frames"),
                      trainable="all modules (tune_llm, tune_visual, projector, diffusion action head, VLLN)")
    return c


COLLECT.update(groot2x32=collect_groot2x32_task)

'''
    anchor = "\ndef main():"
    assert s.count(anchor) == 1
    s = s.replace(anchor, add + anchor)
    compile(s, str(f), "exec"); f.write_text(s); print("AU_PATCHED")
mc = T / "hb_modelcard.py"; s = mc.read_text()
if "b8-table-wipe" not in s:
    a = '    "a6-door-pull": ("A6 — pull a door open", "G1"),\n'
    if s.count(a) == 1:
        shutil.copy2(mc, mc.with_name("." + mc.name + TAG))
        s = s.replace(a, '    "a7-cabinet-close-v2": ("A7 — close the open cabinet door with the right hand (data v2)", "G1"),\n'
                         '    "b8-table-wipe": ("B8 — wipe the tabletop with a flat block held in the right hand", "G1"),\n' + a)
        compile(s, str(mc), "exec"); mc.write_text(s); print("MODELCARD_EDITED")
    else:
        print("MODELCARD anchor count", s.count(a))
J = P / "hf-autoupload/jobs.json"
jobs = json.loads(J.read_text())
shutil.copy2(J, J.with_name("." + J.name + TAG))
for m in ("groot2x32", "psi0", "deltaflow"):
    for t in ("a7v2", "b8"):
        if {"model": m, "task": t} not in jobs:
            jobs.append({"model": m, "task": t})
J.write_text(json.dumps(jobs, indent=1) + "\n"); print("JOBS", len(jobs))
