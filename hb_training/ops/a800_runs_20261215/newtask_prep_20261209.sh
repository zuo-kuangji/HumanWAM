#!/bin/bash
# 2026-12-09 user: GR00T -> Psi-Zero -> FastWAM on every new 3-factor-trimmed dataset. Step 2 (after newtask_dl_20261209.sh):
# align (trim record, 30 Hz, interface vs C6 v2 / A15 v3), register, in-loop MSE caches, GR00T and Psi-Zero views. CPU only, nice.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/newtask-20261209; exec >> $L/prep.log 2>&1; echo "$(date) prep start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
# key dlkey localdir prof
cat > $L/tasks.txt <<'EOT'
a12c a12 a12-parcel-through-bedroom-door-9b5c20c g1
a4c a4 a4-garment-off-rack-v1-a9fc974 g1
a28c a28 a28-cabinet-to-window-table-30hz-9fd6b15 g1
b17c b17 b17-tray-carry-bar-v2-9c2b29b g1
a16t a16 a16-drive-screw-f88436f h2
a19t a19 a19-screw-bottle-99d7abe h2
a2c a2 a2-cup-to-tray-ac1e122 g1
EOT
until [ $(ls $L | grep -cE '^download-.*\.(ok|failed)$') -ge 7 ]; do sleep 60; done
while read -r K D LD PR; do
  [ -f $L/download-$D.ok ] || continue
  REF=c6-bathroom-door-fetch-v2-4d1182b; [ $PR = h2 ] && REF=a15-hitting-nail-v3-139187e
  python3 $G/newtask-20261129/align.py $P/$LD/data $P/$REF/data $K $PR > $L/align-$K.log 2>&1 && touch $L/align-$K.ok || touch $L/align-$K.failed
done < $L/tasks.txt
python3 $L/register.py $G > $L/register.log 2>&1 && touch $L/register.ok || { touch $L/register.failed; echo "$(date) REGISTER_FAILED"; exit 3; }
while read -r K D LD PR; do
  [ -f $L/align-$K.ok ] || continue
  [ -f $G/eval-action-mse/cache/$K/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $K train10 --workers 6 > $L/cache-$K.log 2>&1 )
  [ -f $G/eval-action-mse/cache/$K/train10/meta.json ] && touch $L/cache-$K.ok || touch $L/cache-$K.failed
done < $L/tasks.txt
echo "$(date) caches: $(ls $L | grep -E '^cache-.*\.(ok|failed)$' | tr '\n' ' ')"
groot_lane() {
  while read -r K D LD PR; do
    [ -f $L/cache-$K.ok ] || continue; [ -f $L/groot-$K.ok ] && continue; rm -f $L/groot-$K.failed
    n=$(python3 -c "import json;print(json.load(open('$P/$LD/data/meta/info.json'))['total_episodes'])")
    if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1; cd $G/hb_groot && nice -n 5 python prepare_groot_data.py $K > $L/groot-prepare-$K.log 2>&1 && nice -n 5 python verify_groot_cpu.py $G/groot-data/$K > $L/groot-verify-$K.log 2>&1) \
       && python3 $G/newtrim_big_check.py groot $L/groot-verify-$K.log $n $PR > $L/groot-check-$K.log 2>&1; then
      touch $L/groot-$K.ok; echo "$(date) GROOT_OK $K"
    else touch $L/groot-$K.failed; echo "$(date) GROOT_FAILED $K"; fi
  done < $L/tasks.txt
}
psi0_lane() {
  while read -r K D LD PR; do
    [ -f $L/cache-$K.ok ] || continue; [ -f $L/psi0-$K.ok ] && continue; rm -f $L/psi0-$K.failed
    CAMS=ego,chest; [ $PR = h2 ] && CAMS=head,chest
    if nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --cams $CAMS --force $K > $L/psi0-prepare-$K.log 2>&1 \
       && nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $K > $L/psi0-verify-$K.log 2>&1 && grep -q VERIFY_OK $L/psi0-verify-$K.log; then
      touch $L/psi0-$K.ok; echo "$(date) PSI0_OK $K"
    else touch $L/psi0-$K.failed; echo "$(date) PSI0_FAILED $K"; fi
  done < $L/tasks.txt
}
groot_lane & psi0_lane &
wait; touch $L/views.done; echo "$(date) VIEWS_DONE: $(ls $L | grep -E '\.(ok|failed)$' | tr '\n' ' ')"
