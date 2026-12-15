#!/bin/bash
# 2026-11-29 user (via hb训练部署): FLASH re-trained from scratch on A17 / A18 (cr4, h2_sharpa) and A23 = B8 (g1_sonic_cmd),
# 30000 steps, seed 42, batch 512, workers 40, lr 1e-4, warmup 500, first_history 'frame0' (Humanoid_benchmark bai 8d49ecdf),
# into the small-model batch. Builds the code tree (433ba19 tree + the 433ba198..8d49ecdf patch of evaluation/baselines,
# checked by sha256), adds the jobs to jobs.sh and writes the placement (assign.txt) and go-pool.
set -euo pipefail
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
C=$G/control/notion-small-20261128; S=$(dirname "$(realpath "$0")")
W0=$P/Humanoid_benchmark-bai-433ba19; W=$P/Humanoid_benchmark-bai-8d49ecd
if [ ! -f $W/HB_CODE_COMMIT ] || ! grep -q 8d49ecdf $W/HB_CODE_COMMIT; then
  rm -rf $W.tmp; cp -a $W0 $W.tmp
  (cd $W.tmp && git apply --check $S/flash.patch && git apply $S/flash.patch && sha256sum -c $S/expect.sha256)
  printf '%s\n' 8d49ecdf0d00263822908133f42d7361e16978d7 \
    'Humanoid_benchmark bai 8d49ecdf: FLASH first_history frame0 (owner 2026-11-29); tree = 433ba19 tree + git diff 433ba198..8d49ecdf of evaluation/baselines' > $W.tmp/HB_CODE_COMMIT
  rm -rf $W; mv $W.tmp $W
fi
(cd $W && sha256sum -c $S/expect.sha256 > /dev/null && echo "tree ok: $W")
$G/envs/hb-baselines/bin/python -m py_compile $W/evaluation/baselines/*.py && echo "py_compile ok"
if ! grep -q 'flash_a17f0' $C/jobs.sh; then
  cp $C/jobs.sh $C/jobs.sh.bak-flashf0-20261129
  python3 - $C/jobs.sh <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
fn = r'''Q_FR="owner 2026-11-29: 改训练代码，开头的历史改成复制第一帧，在 A17、A18、A23 上都重训 FLASH……这次重训直接安排30000步; steps 30000 instead of the step rule (HumanWAM bai 264cc1f)"
frs() {  # key data contract inloop cache   (FLASH from scratch, first_history frame0, code bai 8d49ecdf)
  W=$P/Humanoid_benchmark-bai-8d49ecd
  OUT=$P/flash-runs/$1-b512-f0-s30000
  A=(--policy flash --contract $3 --dataset $P/$2/data --steps 30000 --batch-size 512 --seed 42 --lr 1e-4 --warmup 500
     --workers 40 --log-every 50 --cache-dir $G/flash-cache/$5 --inloop-task $4 --inloop-code $G/eval-action-mse
     --protocol-exception "$Q_FR")
}
case $J in'''
cases = '''  flash_a17f0) frs a17cr4 a17-unscrew-bottle-cropped-v4-f710531 h2_sharpa a17cr4 a17cr4 ;;
  flash_a18f0) frs a18cr4 a18-pour-water-cropped-v4-73fd522 h2_sharpa a18cr4 a18cr4 ;;
  flash_b8f0)  frs b8 b8-table-wipe-v1-3b2e618 g1_sonic_cmd b8c b8c ;;
  *) echo "unknown job $J"; exit 9 ;;'''
assert s.count('case $J in') == 1 and s.count('  *) echo "unknown job $J"; exit 9 ;;') == 1
s = s.replace('case $J in', fn, 1).replace('  *) echo "unknown job $J"; exit 9 ;;', cases, 1)
open(p, 'w').write(s); print('jobs.sh updated')
PY
fi
bash -n $C/jobs.sh && echo "jobs.sh syntax ok"
for J in flash_a17f0 flash_a18f0 flash_b8f0; do (source $C/jobs.sh; echo "$J -> $OUT W=$W"; ls -d ${A[5]} > /dev/null && echo "  data ok ${A[5]}"); done
# placement: rank 2 B7 green FM-DiT + FLASH B8 after GR00T A18; rank 3 the 4 FM-DiT of the packing test;
# ranks 0,1 FLASH A17 / A18 after GR00T A17 (~02:00) -> every node keeps at least one job
[ -f $C/assign.txt ] && cp $C/assign.txt $C/assign.txt.bak-20261129
printf '%s\n' '0 flash_a17f0' '1 flash_a18f0' '2 fm_b7gv3' '2 flash_b8f0' '3 fm_b8' '3 fm_basketv2' '3 fm_a10v3' '3 fm_b6v7' > $C/assign.txt
ls $C/tree.ok && date -u > $C/go-pool && echo "assign + go-pool written"
cat $C/assign.txt
