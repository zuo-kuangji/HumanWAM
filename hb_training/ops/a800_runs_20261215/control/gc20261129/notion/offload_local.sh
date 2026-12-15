#!/bin/bash
# 2026-11-30 user rule (via hb训练部署): everything that can live on the shared NAS without hurting our efficiency goes there;
# only what must stay local stays local. Unused frame caches / data / checkpoints on this node's local disk and /dev/shm are
# copied to the NAS (stream copy), every file checked for size + sha256 on both sides, and only then the original is removed.
# Paths with an open file descriptor (a running job) are skipped. Usage: setsid nohup bash offload_local.sh > /dev/null 2>&1 &
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
H=$(hostname | sed 's/.*-\(master-0\|worker-[0-9]\)$/\1/'); DST=$P/local-offload-20261130/$H
L=$DST/_log; mkdir -p $L; exec >> $L/offload.log 2>&1; exec 9> /tmp/hb_offload.lock; flock -n 9 || exit 0
MAN=$L/manifest.tsv; [ -s $MAN ] || printf 'utc\tsource\tnas_copy\tfiles\tbytes\tsha256_list\n' > $MAN
in_use() { ls -l /proc/[0-9]*/fd 2>/dev/null | grep -q -- "-> $1\(/\|$\)"; }
cands=()
for d in /dev/shm/hb_*; do [ -e "$d" ] && cands+=("$d"); done
for d in /root/hb_models/baselines/cache/*; do [ -e "$d" ] && cands+=("$d"); done
for d in /tmp/hb_act_hfds /tmp/pipcache-groot /root/.cache/pip /root/.cache/huggingface/datasets /root/.cache/huggingface/xet; do
  [ -e "$d" ] && cands+=("$d")
done
echo "$(date -u) $H: ${#cands[@]} candidates"
for src in "${cands[@]}"; do
  if in_use "$src"; then echo "$(date -u) SKIP in use: $src"; continue; fi
  dst=$DST$src; mkdir -p "$(dirname "$dst")"
  echo "$(date -u) copy $src ($(du -sh "$src" | cut -f1))"
  [ -e "$dst" ] && { echo "$(date -u) $dst already exists, skipped (check by hand)"; continue; }
  nice -n 19 ionice -c3 cp -a "$src" "$(dirname "$dst")/" || { echo "$(date -u) COPY FAILED $src"; continue; }
  in_use "$src" && { echo "$(date -u) became in use during copy, original kept: $src"; continue; }
  tag=$(echo "$src" | tr '/' '_'); S1=$L/sha$tag.src; S2=$L/sha$tag.nas
  if [ -d "$src" ]; then
    (cd "$src" && find . -type f -printf '%s %p\n' | sort -k2) > $S1.size
    (cd "$dst" && find . -type f -printf '%s %p\n' | sort -k2) > $S2.size
    (cd "$src" && find . -type f -print0 | sort -z | xargs -0 -r nice -n 19 sha256sum) > $S1
    (cd "$dst" && find . -type f -print0 | sort -z | xargs -0 -r nice -n 19 sha256sum) > $S2
  else
    stat -c '%s %n' "$src" | sed "s#$src#./$(basename $src)#" > $S1.size; stat -c '%s %n' "$dst" | sed "s#$dst#./$(basename $src)#" > $S2.size
    (cd "$(dirname $src)" && sha256sum "./$(basename $src)") > $S1; (cd "$(dirname $dst)" && sha256sum "./$(basename $src)") > $S2
  fi
  if cmp -s $S1.size $S2.size && cmp -s $S1 $S2 && [ -s $S1 ]; then
    n=$(wc -l < $S1); b=$(awk '{s+=$1} END {print s}' $S1.size)
    rm -rf "$src" && printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$src" "$dst" "$n" "$b" "$S2" >> $MAN
    echo "$(date -u) VERIFIED and removed original: $src ($n files, $b bytes) -> $dst"
  else
    echo "$(date -u) MISMATCH, original kept: $src (see $S1 / $S2)"
  fi
done
df -h / /dev/shm | sed 's/^/  /'
echo "$(date -u) OFFLOAD_DONE"
