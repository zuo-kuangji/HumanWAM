#!/bin/bash
# 2026-11-22 user: GR00T / Psi-Zero on the newest data still missing on HF (CPU only, master-0, nice):
#   GR00T  b7t (B7 black trimmed @949da46, first 100 of 107 as FastWAM / DF / pi0.5), b7gt (B7 green trimmed v2 @22e3b83, all 421),
#          b5ss (B5 standing start @913f5a1, all 100)
#   Psi-Zero the same three (g1) + a18cr2 / a17cr2 (h2, head + chest)
# Markers in $L: groot-<t>.ok|.failed, psi0-<t>.ok|.failed.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/gp-20261122
mkdir -p $L; exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT
groot() {  # $1 task $2 episodes
  if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py $1 > $L/groot-prepare-$1.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/$1 > $L/groot-verify-$1.log 2>&1) \
     && python3 $G/a37v3_groot_check.py $L/groot-verify-$1.log $2 > $L/groot-check-$1.log 2>&1; then
    touch $L/groot-$1.ok; echo "$(date) GROOT_OK $1"
  else touch $L/groot-$1.failed; echo "$(date) GROOT_FAILED $1"; fi
}
psi0() {  # $1 task $2 extra prepare args
  if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py $2 --force $1 > $L/psi0-prepare-$1.log 2>&1 \
     && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $1 > $L/psi0-verify-$1.log 2>&1 \
     && grep -q VERIFY_OK $L/psi0-verify-$1.log; then
    touch $L/psi0-$1.ok; echo "$(date) PSI0_OK $1"
  else touch $L/psi0-$1.failed; echo "$(date) PSI0_FAILED $1"; fi
}
groot b7t 100; groot b7gt 421; groot b5ss 100
psi0 b7t ""; psi0 b7gt ""; psi0 b5ss ""; psi0 a18cr2 "--cams head,chest"; psi0 a17cr2 "--cams head,chest"
touch $L/prep.done; echo "$(date) ALL_DONE"
