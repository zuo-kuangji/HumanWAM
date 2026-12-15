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
REV = "d3abb4cdd2f2d5db01a69f7e913e85182ca701b0"
DATA = "a10-trolley-push-v2-d3abb4c"
TAG = ".bak-a10v2-20261113"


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
write(G / "dl_a10v2.py", f'''# 2026-11-13: A10 trolley push v2 (150 episodes) download, review extras/ skipped, HF rate-limit back-off.
import sys, time
from pathlib import Path
from huggingface_hub import snapshot_download
P = sys.argv[1]
tok = Path('/root/.hb-secrets/hf_token').read_text().strip()
repo, rev, out = 'humanoid-benchmark/a10-trolley-push-expert-v2', '{REV}', P + '/{DATA}/data'
for attempt in range(60):
    try:
        snapshot_download(repo, repo_type='dataset', revision=rev, local_dir=out, token=tok, max_workers=4,
                          allow_patterns=['data/*', 'videos/*', 'meta/*', 'README.md', '.gitattributes'])
        print('A10V2_DONE', out, flush=True); break
    except Exception as e:
        print(time.strftime('%H:%M:%S'), 'retry', attempt, type(e).__name__, str(e)[:120], flush=True); time.sleep(310)
else:
    print('GAVE_UP', flush=True); sys.exit(1)
''', 0o644)

# ---------------------------------------------------------------- task registration (all 150 episodes: user 2026-11-13)
edit(G / "hb_groot/prepare_groot_data.py", [(
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None),  # HF door-pull-expert-v1 @cf3ee9b (A6)\n',
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None),  # HF door-pull-expert-v1 @cf3ee9b (A6)\n'
    f'    "a10v2": (P / "{DATA}/data", None),  # HF a10-trolley-push-expert-v2 @d3abb4c, all 150 episodes (user 2026-11-13)\n', 1)])
edit(G / "hb_psi0/prepare_data.py", [(
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None, "g1"),',
    f'    "a10v2": (P / "{DATA}/data", None, "g1"),  # HF a10-trolley-push-expert-v2 @d3abb4c, all 150 episodes\n'
    '    "a6": (P / "a6-door-pull-v1-cf3ee9b/data/door_pull", None, "g1"),', 1)])
edit(G / "hb_psi0/hb_args.py", [('"a6", "a1", "c6t"', '"a6", "a1", "a10v2", "c6t"', 1)])
T = P / "hf-sidecar-tools-20261110"
edit(T / "hb_autoupload.py", [(
    '               (HFDATA, dict(a1="a1-ground-object-pickup-expert-v1 @f47f07e"))):\n',
    '               (HFDATA, dict(a1="a1-ground-object-pickup-expert-v1 @f47f07e")),\n'
    '               (TASKDIR, dict(a10v2="a10-trolley-push-v2")),\n'
    '               (DESC, dict(a10v2="Walk to the platform trolley, grasp the handle with both hands and push it alongside the box")),\n'
    '               (TASKNAME, dict(a10v2="A10 trolley push v2 (G1, 150 episodes)")),\n'
    '               (HFDATA, dict(a10v2="a10-trolley-push-expert-v2 @d3abb4c (all 150 episodes)"))):\n', 1)])
edit(T / "hb_modelcard.py", [(
    '    "a6-door-pull": ("A6 — pull a door open", "G1"),\n',
    '    "a6-door-pull": ("A6 — pull a door open", "G1"),\n'
    '    "a10-trolley-push-v2": ("A10 v2 — push a platform trolley alongside a box (150 episodes)", "G1"),\n', 1)])
J = P / "hf-autoupload/jobs.json"
jobs = json.loads(J.read_text())
for m in ("grootft", "psi0", "deltaflow"):
    if {"model": m, "task": "a10v2"} not in jobs:
        jobs.append({"model": m, "task": "a10v2"})
J.write_text(json.dumps(jobs, indent=1) + "\n"); print("JOBS +a10v2 (grootft, psi0, deltaflow)")

write(G / "hb_groot/groot_quad_a10v2.sh", '#!/bin/bash\n# Relay cmd item (2026-11-13): GR00T A10 v2 (150 episodes) full fine-tune on all 4 nodes (4 x 8 x 8 = 256, 4000 steps).\n'
      'exec bash "$(dirname "$(realpath "$0")")/groot_quad_ft.sh" a10v2 8 29650\n')
write(G / "hb_b512/psi0_quad_a10v2.sh", '#!/bin/bash\n# Relay cmd item (2026-11-13): Psi-Zero A10 v2 (150 episodes) on all 4 nodes, 4 x 8 x 16 = 512, 4000 steps.\n'
      'G=$(dirname "$(dirname "$(realpath "$0")")")\nexec bash "$G/hb_b512/psi0_multi.sh" a10v2 4 "$RANK" "$MASTER_ADDR" 30770 16\n')
write(G / "hb_deltaflow/deltaflow_a10v2.sh", '#!/bin/bash\n# hb_relay cmd item: Delta Flow A10 v2 (all 150 episodes), 8000 steps. Skipped until the 150-episode loader is in place.\n'
      'GG=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109\n'
      '[ -f "$GG/control/deltaflow-a10v2-ready" ] || { echo "SKIP deltaflow a10v2: 150-episode Delta Flow loader not ready"; exit 3; }\n'
      'exec bash "$(dirname "$(realpath "$0")")/deltaflow_task.sh" a10v2\n')
write(G / "a10v2_prep_20261113.sh", f'''#!/bin/bash
# 2026-11-13: download + prepare + CPU-verify A10 v2 (150 episodes) for GR00T and Psi-Zero (niced, idle IO).
P={P}
G=$P/policies-20261109
L=$G/a10v2-20261113
mkdir -p $L
exec >> $L/prep.log 2>&1
echo "$(date) start"
nice -n 19 ionice -c3 $G/envs/psi0/bin/python $G/dl_a10v2.py $P > $P/dl-a10v2-20261113.log 2>&1
grep -q A10V2_DONE $P/dl-a10v2-20261113.log || {{ echo DOWNLOAD_FAILED; exit 1; }}
echo "$(date) download done"
(E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 ionice -c3 python prepare_groot_data.py a10v2 > $L/groot-prepare.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 ionice -c3 python verify_groot_cpu.py $G/groot-data/a10v2 > $L/groot-verify.log 2>&1) && echo "GROOT_OK" || echo "GROOT_FAILED"
(env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 ionice -c3 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force a10v2 > $L/psi0-prepare.log 2>&1 && env -u RANK -u WORLD_SIZE -u MASTER_ADDR nice -n 19 ionice -c3 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task a10v2 > $L/psi0-verify.log 2>&1) && echo "PSI0_OK" || echo "PSI0_FAILED"
echo "$(date) ALL_DONE"
''')
print("A10V2_SETUP_DONE")
