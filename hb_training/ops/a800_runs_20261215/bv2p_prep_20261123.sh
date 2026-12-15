#!/bin/bash
# 2026-11-23 user: GR00T + Psi-Zero basket v2 (HF a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40, 100 ep) from each base.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/bv2p-20261123
mkdir -p $L; exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT
if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py basketv2p > $L/groot-prepare-basketv2p.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/basketv2p > $L/groot-verify-basketv2p.log 2>&1) \
   && python3 $G/a37v3_groot_check.py $L/groot-verify-basketv2p.log 100 > $L/groot-check-basketv2p.log 2>&1; then
  touch $L/groot-basketv2p.ok; echo "$(date) GROOT_OK basketv2p"
else touch $L/groot-basketv2p.failed; echo "$(date) GROOT_FAILED basketv2p"; fi
if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force basketv2p > $L/psi0-prepare-basketv2p.log 2>&1 \
   && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task basketv2p > $L/psi0-verify-basketv2p.log 2>&1 \
   && grep -q VERIFY_OK $L/psi0-verify-basketv2p.log; then
  touch $L/psi0-basketv2p.ok; echo "$(date) PSI0_OK basketv2p"
else touch $L/psi0-basketv2p.failed; echo "$(date) PSI0_FAILED basketv2p"; fi
touch $L/prep.done; echo "$(date) ALL_DONE"
