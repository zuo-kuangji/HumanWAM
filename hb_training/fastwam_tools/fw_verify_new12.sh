#!/bin/bash
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109; export G
F=$G/fastwam; E=$G/envs/fastwam/bin/python; exec >> $F/verify-new12.log 2>&1
until grep -qE "PREP_DONE" $F/prep-new12.log; do sleep 10; done
export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT $(compgen -e | grep -E "^PET_")
cd $F/FastWAM
while read t prof src; do
  echo "== $(date -u) $t"; nice -n 19 $E $F/tools/fw_verify_new12.py $t $prof > $F/verify-$t.log 2>&1
  grep -E '^(BATCH|LABELS|INLOOP|HB_FW_AUG|HBFW_NORM_V2 )|Error' $F/verify-$t.log | cut -c1-1500
done < $F/tasks-new12.txt
echo "VERIFY_DONE $(date -u)"
