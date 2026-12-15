# 2026-11-29 tail small models (user: small models before big models; only 3-factor trimmed data): A15 v3 and C6 v2,
# FM-DiT / FLASH / ODE / ACT, steps by the step rule (ceil1000(base x mean frames / 544.33); A15 v3 575.1, C6 v2 2068.5),
# seeds: FM-DiT / FLASH / ODE 42, ACT 0 (hb_baselines). Code: Humanoid_benchmark bai bf40b9df. Sourced with J=<job>.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-bf40b9d
Q="owner 2026-11-29: tail on 3-factor trimmed data; step rule (HumanWAM main dfa3a26); small models before big models"
declare -A DS=([a15v3]=a15-hitting-nail-v3-139187e [c6v2]=c6-bathroom-door-fetch-v2-4d1182b)
declare -A CT=([a15v3]=h2_sharpa [c6v2]=g1_sonic_cmd)
K=${J#*_}; M=${J%%_*}; D=$P/${DS[$K]}/data
case $J in
  fmdit_a15v3) N=62000 ;; fmdit_c6v2) N=221000 ;; flash_a15v3) N=13000 ;; flash_c6v2) N=46000 ;;
  ode_a15v3) N=6000 ;; ode_c6v2) N=20000 ;; act_a15v3) N=5000 ;; act_c6v2) N=16000 ;; *) echo "unknown job $J"; exit 9 ;;
esac
COMMON=(--contract ${CT[$K]} --dataset $D --steps $N --batch-size 512 --log-every 50 --inloop-task $K --inloop-code $G/eval-action-mse)
case $M in
  fmdit) OUT=$P/fmdit-runs/$K-fm_dit-b512-s$N
         A=(--policy fm_dit "${COMMON[@]}" --seed 42 --workers 32 --cache-dir /dev/shm/hb_fmdit_cache_$K --protocol-exception "$Q; FM-DiT v1 base 58000") ;;
  flash) OUT=$P/flash-runs/$K-b512-f0-s$N
         A=(--policy flash "${COMMON[@]}" --seed 42 --lr 1e-4 --warmup 500 --workers 40 --cache-dir $G/flash-cache/$K --protocol-exception "$Q; FLASH base 12000") ;;
  ode)   OUT=$P/ode-runs/$K-b512-s$N
         A=(--policy ode_mlp "${COMMON[@]}" --seed 42 --lr 1e-4 --warmup 500 --workers 32 --cache-dir $G/flash-cache/$K --protocol-exception "$Q; ODE base 5000") ;;
  act)   OUT=$P/act-runs/$K-b512-s$N
         A=(--policy act "${COMMON[@]}" --seed 0 --workers 32 --cache-dir $G/act-cache/$K --protocol-exception "$Q; ACT base 4000, hb_baselines seed 0") ;;
esac
