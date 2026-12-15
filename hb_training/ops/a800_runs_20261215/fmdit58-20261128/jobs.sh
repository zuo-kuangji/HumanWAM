# 2026-11-28 evening, user via hb训练部署: FM-DiT v1 base steps 30000 -> 58000 (HumanWAM bai 6c8e256); long continuations
# use the from-scratch peak and warm-up (Humanoid_benchmark bai 8ec413cf). Sourced by side2.sh with J=<job name>.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-8ec413c
USER_Q="owner 2026-11-28: 这些 FMDIT 都续训，并且续训的步数比较多的就不需要去降低学习率的峰值。我觉得学习率峰值可以跟从头训一样去安排，在这些需要续训这么多步的训练上。基准步数改为58000可以。"
scratch() {  # key data_dir steps frames_per_episode
  OUT=$P/fmdit-runs/$1-fm_dit-b512-s$3
  A=(--policy fm_dit --contract g1_sonic_cmd --dataset $P/$2/data --steps $3 --batch-size 512 --seed 42 --workers 32 --log-every 50
     --cache-dir /dev/shm/hb_fmdit_cache_$1 --inloop-task $1c --inloop-code $G/eval-action-mse
     --protocol-exception "owner 2026-11-28: FM-DiT v1 base steps 58000 (HumanWAM bai 6c8e256); steps = ceil1000(58000 x $4 frames per episode / 544.33) = $3; commanded hands (owner 2026-11-27)")
}
cont() {  # key data_dir more_steps total
  OUT=$P/fmdit-runs/$1-fm_dit-b512-s30000-cont$(( $3 / 1000 ))k
  A=(--policy fm_dit --contract h2_sharpa --dataset $P/$2/data --init-from $P/fmdit-runs/$1-fm_dit-b512-s30000/checkpoints/step-030000
     --steps $3 --lr 1e-4 --warmup 500 --batch-size 512 --seed 42 --workers 32 --log-every 50
     --cache-dir /dev/shm/hb_fmdit_cache_$1 --inloop-task $1 --inloop-code $G/eval-action-mse
     --continuation-exception "$USER_Q"
     --protocol-exception "owner 2026-11-28: FM-DiT v1 base steps 58000 (HumanWAM bai 6c8e256); 30000 + $3 = $4 total steps")
}
case $J in
  fd_b6v7)  scratch b6v7  b6-pedal-bin-v7-64e19a4 64000 594.8 ;;
  fd_b7gv3) scratch b7gv3 b7-green-clothes-hamper-v3-81b2982 81000 753.2 ;;
  fd_b7bv2) scratch b7bv2 b7-black-clothes-hamper-v2-c1ed7a8 80000 748.1 ;;
  fd_b8)    scratch b8    b8-table-wipe-v1-3b2e618 66000 614.98 ;;
  fd_a10v3) scratch a10v3 a10-trolley-push-v3-6e410c5 91000 846.55 ;;
  fd_a17c)  cont a17cr4 a17-unscrew-bottle-cropped-v4-f710531 24000 54000 ;;
  fd_a18c)  cont a18cr4 a18-pour-water-cropped-v4-73fd522 22000 52000 ;;
  *) echo "unknown job $J"; exit 9 ;;
esac
