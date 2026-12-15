#!/bin/bash
# 2026-11-30 install of the FastWAM b8cmd plan (master-0, once). Log: control/gc20261129/fwb8/setup.log
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
C2=$G/control/gc20261129; S=$C2/fwb8
exec >> $S/setup.log 2>&1; set -x; date -u
bash -n $S/fastwam_cont_b8cmd.sh && bash -n $S/stop_for_fwb8.sh && bash -n $S/b8cmd_prep.sh || exit 1
cp $S/fastwam_cont_b8cmd.sh $G/hb_fastwam/fastwam_cont_b8cmd.sh
cat > $G/hb_groot/hold_after_fwb8_20261130.sh <<'EOF'
#!/bin/bash
# 2026-11-30: after FastWAM b8cmd, every rank waits here until $G/control/after-fwb8-20261130.go names a script to exec
# (the resume of Psi-Zero A15 v3 / GR00T A15 v3 and the tail); after-fwb8-20261130.skip -> exit 0.
G=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109
F=$G/control/after-fwb8-20261130.go
echo "$(date -u) hold after fwb8, rank ${RANK:-?} $(hostname)"
while true; do
  if [ -s $F ]; then S=$(head -1 $F); echo "$(date -u) go: $S"; exec bash "$S"; fi
  [ -f $G/control/after-fwb8-20261130.skip ] && { echo "$(date -u) skip"; exit 0; }
  sleep 30
done
EOF
bash -n $G/hb_groot/hold_after_fwb8_20261130.sh
Q=$G/gq/queue.txt; cp $Q $Q.bak-fwb8-20261130
python3 - $Q <<'EOF'
import sys
p = sys.argv[1]; L = open(p).read().split('\n')
assert 'hold_after_small_20261128.sh' in L[96], L[96]
if not any('fastwam_cont_b8cmd.sh' in l for l in L):
    G = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109'
    L[97:97] = ['# 2026-11-30 user (plan B): FastWAM A23 / B8 +4000 on commanded hands, 4 nodes, then hold for the resume',
                'cmd ' + G + '/hb_fastwam/fastwam_cont_b8cmd.sh',
                'cmd ' + G + '/hb_groot/hold_after_fwb8_20261130.sh']
    open(p + '.new', 'w').write('\n'.join(L))
EOF
[ -f $Q.new ] && mv $Q.new $Q
grep -n '^cmd' $Q | sed -n '1,200p' | tail -5
cd /tmp && (setsid nohup bash $S/b8cmd_prep.sh > /dev/null 2>&1 < /dev/null &)
(setsid nohup bash $S/stop_for_fwb8.sh > /dev/null 2>&1 < /dev/null &)
sleep 2; pgrep -af 'b8cmd_prep|stop_for_fwb8'
echo FWB8_SETUP_DONE
