#!/bin/bash
# 2026-11-28 relay item: Psi-Zero A17 (ranks 0,1) and A18 (ranks 2,3) continued 8000 steps at once (hb_b512/psi0_cont8k.sh).
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
case ${RANK:?} in 0|1) exec bash $G/hb_b512/psi0_cont8k.sh a17cr4 30920 ;; *) exec bash $G/hb_b512/psi0_cont8k.sh a18cr4 30930 ;; esac
