# 2026-11-28 B5 full chair push (A22), commanded hands: exact training arguments (sourced by prep.sh and side.sh).
# Steps (owner 11-28 rule): ceil1000(base x 430.75 frames per episode / 544.33): ACT 4000 -> 3166 -> 4000; FM-DiT 30000 -> 23740 -> 24000.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
D=$P/b5-chair-push-v1-b85b7e9
ACT_OUT=$P/act-runs/b5-b512-s4000
ACT_ARGS=(--policy act --contract g1_sonic_cmd --dataset $D/data --steps 4000 --batch-size 512 --warmup 200 --seed 0 --workers 32
          --log-every 50 --cache-dir /dev/shm/hb_act_cache_b5c --inloop-task b5c --inloop-code $G/eval-action-mse
          --protocol-exception "owner 2026-11-28: steps = ceil1000(base x mean frames per episode / 544.33, A20 basket v2); ACT base 4000 -> 3166 -> 4000 on B5 full chair push (430.75 frames per episode); commanded hands (owner 2026-11-27)")
FMDIT_OUT=$P/fmdit-runs/b5-fm_dit-b512-s24000
FMDIT_ARGS=(--policy fm_dit --contract g1_sonic_cmd --dataset $D/data --steps 24000 --batch-size 512 --seed 42 --workers 32
            --log-every 50 --cache-dir /dev/shm/hb_fmdit_cache_b5c --inloop-task b5c --inloop-code $G/eval-action-mse
            --protocol-exception "owner 2026-11-28: steps = ceil1000(base x mean frames per episode / 544.33, A20 basket v2); FM-DiT base 30000 -> 23740 -> 24000 on B5 full chair push (430.75 frames per episode); commanded hands (owner 2026-11-27)")
