#!/bin/bash
# 2026-11-22: Psi-Zero view for a14cr3a (A14 cropped-v3, head + chest, h2p) after the first chain (gp_prep_20261122.sh) is done.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/gp-20261122
exec >> $L/prep2.log 2>&1
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT
until [ -f $L/prep.done ]; do sleep 30; done
echo "$(date) start a14cr3a"
if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --cams head,chest --force a14cr3a > $L/psi0-prepare-a14cr3a.log 2>&1 \
   && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task a14cr3a > $L/psi0-verify-a14cr3a.log 2>&1 \
   && grep -q VERIFY_OK $L/psi0-verify-a14cr3a.log; then touch $L/psi0-a14cr3a.ok; echo "$(date) PSI0_OK a14cr3a"
else touch $L/psi0-a14cr3a.failed; echo "$(date) PSI0_FAILED a14cr3a"; fi
