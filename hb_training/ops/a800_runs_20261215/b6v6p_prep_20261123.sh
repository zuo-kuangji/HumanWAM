#!/bin/bash
# 2026-11-23 user: GR00T + Psi-Zero pure B6 v6 (HF b6-pedal-bin @ad2f5bf0 root v6, all 542 episodes), from each base model.
# Markers in $L: groot-b6v6p.ok|.failed, psi0-b6v6p.ok|.failed
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/b6v6p-20261123
mkdir -p $L; exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT
if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py b6v6p > $L/groot-prepare-b6v6p.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/b6v6p > $L/groot-verify-b6v6p.log 2>&1) \
   && python3 $G/a37v3_groot_check.py $L/groot-verify-b6v6p.log 542 > $L/groot-check-b6v6p.log 2>&1; then
  touch $L/groot-b6v6p.ok; echo "$(date) GROOT_OK b6v6p"
else touch $L/groot-b6v6p.failed; echo "$(date) GROOT_FAILED b6v6p"; fi
if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force b6v6p > $L/psi0-prepare-b6v6p.log 2>&1 \
   && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task b6v6p > $L/psi0-verify-b6v6p.log 2>&1 \
   && grep -q VERIFY_OK $L/psi0-verify-b6v6p.log; then
  touch $L/psi0-b6v6p.ok; echo "$(date) PSI0_OK b6v6p"
else touch $L/psi0-b6v6p.failed; echo "$(date) PSI0_FAILED b6v6p"; fi
touch $L/prep.done; echo "$(date) ALL_DONE"
