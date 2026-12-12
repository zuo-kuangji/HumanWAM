#!/bin/bash
# 2026-12-12 hb训练部署 (fork): CPU-only FastWAM preparation of the six new 3-factor-trimmed tasks (user 12-09: GR00T -> Psi0 -> FastWAM).
# nice 19, few threads: Psi-Zero is training on this node. Log $G/fastwam/prep-new12.log
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; F=$G/fastwam; E=$G/envs/fastwam/bin/python; N=$G/newtask-20261209
exec 9> /tmp/fw_prep_new12.lock; flock -n 9 || exit 0
exec >> $F/prep-new12.log 2>&1
echo "$(date -u) start"
renice -n 19 $$ > /dev/null; ionice -c3 -p $$ 2>/dev/null
export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
export HB_AUG_DIR=$G/hb_groot OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ARROW_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT $(compgen -e | grep -E "^PET_")
TC=$F/text-cache/all
cat > $F/tasks-new12.txt <<EOF
a12c g1 a12-parcel-through-bedroom-door-9b5c20c
a4c g1 a4-garment-off-rack-v1-a9fc974
a28c g1 a28-cabinet-to-window-table-30hz-9fd6b15
b17c g1 b17-tray-carry-bar-v2-9c2b29b
a16t h2 a16-drive-screw-f88436f
a19t h2 a19-screw-bottle-99d7abe
EOF
DIRS=
while read t prof src; do
  D=$F/data/$t; S=$P/$src/data
  ls $P/$src/meta/stall_trim_3factor.json $S/meta/stall_trim_3factor.json 2>/dev/null | head -1 | grep -q . || { echo "NO_STALL_TRIM $t"; continue; }
  if [ ! -f $D/meta/hb_fastwam_interface.json ]; then
    if [ $prof = g1 ]; then $E $F/tools/hb_fastwam_convert_cmd.py $S $D && date -u > $D/meta/hb_cmd_hands.ok
    else $E $F/tools/hb_fastwam_convert.py h2 $S $D; fi || { echo "CONVERT_FAILED $t"; continue; }
  fi
  DIRS="$DIRS,\"$D\""
done < $F/tasks-new12.txt
DIRS="[${DIRS#,}]"
echo "$(date -u) CONVERTED $DIRS"
cd $F/FastWAM
n0=$(ls $TC | wc -l)
$E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=$DIRS" "data.train.text_embedding_cache_dir=$TC" > $F/text-new12.log 2>&1 && echo "$(date -u) TEXT_OK $n0 -> $(ls $TC | wc -l) files" || { echo "$(date -u) TEXT_FAILED"; tail -n 3 $F/text-new12.log | cut -c1-400; }
echo "$(date -u) PREP_DONE"
