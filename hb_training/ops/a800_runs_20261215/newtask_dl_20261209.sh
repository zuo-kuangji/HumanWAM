#!/bin/bash
# 2026-12-09 user: train GR00T -> Psi-Zero -> FastWAM on every new 3-factor-trimmed HF dataset never trained before.
# Step 1: download (company gateway in-process, no Xet, all videos, sizes checked) into $P/<localdir>/data, pinned revision.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/newtask-20261209; mkdir -p $L; exec >> $L/prep.log 2>&1; echo "$(date) download start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
cat > $L/repos.txt <<'EOT'
a12 a12-parcel-through-bedroom-door 9b5c20c9 a12-parcel-through-bedroom-door-9b5c20c
a4 a4-garment-off-rack-expert-v1 a9fc974d a4-garment-off-rack-v1-a9fc974
a28 a28-cabinet-to-window-table-30hz 9fd6b15e a28-cabinet-to-window-table-30hz-9fd6b15
a2 a2-cup-to-tray ac1e1221 a2-cup-to-tray-ac1e122
a16 a16-drive-screw f88436ff a16-drive-screw-f88436f
b17 b17-tray-carry-bar-expert-v2 9c2b29b5 b17-tray-carry-bar-v2-9c2b29b
a19 a19-screw-bottle 99d7abe0 a19-screw-bottle-99d7abe
EOT
python3 - $G/newtrim-20261127/dl.py $L/dl_allvid.py <<'PY'
import sys
s = open(sys.argv[1]).read()
a = "f'videos/*/observation.images.{c1}/*', f'videos/*/observation.images.{c2}/*'"
assert s.count(a) == 1
open(sys.argv[2], 'w').write(s.replace(a, "'videos/*'"))
PY
grep -q "'videos/\*'" $L/dl_allvid.py || { echo "dl patch failed"; exit 3; }
while read -r K R V D; do
  [ -f $L/download-$K.ok ] && continue; rm -f $L/download-$K.failed
  ( $G/envs/psi0/bin/python $L/dl_allvid.py $P/$D humanoid-benchmark/$R $V x x > $L/download-$K.log 2>&1 \
      && touch $L/download-$K.ok || touch $L/download-$K.failed ) &
  sleep 5
done < $L/repos.txt
wait; echo "$(date) downloads: $(ls $L | grep -E 'download-.*\.(ok|failed)' | tr '\n' ' ')"
