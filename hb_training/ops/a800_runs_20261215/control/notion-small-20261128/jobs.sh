# 2026-11-28 small-model batch (user via hb训练部署), sourced by pool.sh with J=<job>. Code: bai 433ba198.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
W=$P/Humanoid_benchmark-bai-433ba19
Q_FM="owner 2026-11-28: 这些 FMDIT 都续训，并且续训的步数比较多的就不需要去降低学习率的峰值。我觉得学习率峰值可以跟从头训一样去安排，在这些需要续训这么多步的训练上。基准步数改为58000可以。 / 能不能把8卡全用上呢？把训练都交给 A800 那边。 (measured-hand run continued on the commanded hands, bai 433ba198)"
Q_FO="owner 2026-11-28: “A17、A18 的 FLASH 和 ODE ” 我怀疑也是没训练够，你把这两个模型也让 A800 安排上续训，各续训10000个步，然后看一下 MSE， 选一下 MSE 最低的 checkpoint 来再评估一下试试 (peak lr and warm-up = the from-scratch values, as the FM-DiT / GR00T continuations of 2026-11-28)"
fmc() {  # key data src_run src_step more total inloop
  OUT=$P/fmdit-runs/$1-fm_dit-b512-cont$(( $5 / 1000 ))k
  A=(--policy fm_dit --contract g1_sonic_cmd --dataset $P/$2/data --init-from $P/fmdit-runs/$3/checkpoints/$4
     --steps $5 --lr 1e-4 --warmup 500 --batch-size 512 --seed 42 --workers 32 --log-every 50
     --cache-dir /dev/shm/hb_fmdit_cache_$1 --inloop-task $7 --inloop-code $G/eval-action-mse
     --continuation-exception "$Q_FM" --protocol-exception "owner 2026-11-28: FM-DiT v1 base steps 58000 (HumanWAM bai 6c8e256); $3 $4 + $5 = $6 total steps")
}
foc() {  # run_family task policy data tag src_step workers
  OUT=$P/$1-runs/$2-b512-$5-cont10k
  A=(--policy $3 --contract h2_sharpa --dataset $P/$4/data --init-from $P/$1-runs/$2-b512-$5/checkpoints/$6
     --steps 10000 --lr 1e-4 --warmup 500 --batch-size 512 --seed 42 --workers $7 --log-every 50
     --cache-dir $G/flash-cache/$2 --inloop-task $2 --inloop-code $G/eval-action-mse --continuation-exception "$Q_FO")
}
Q_FR="owner 2026-11-29: 改训练代码，开头的历史改成复制第一帧，在 A17、A18、A23 上都重训 FLASH……这次重训直接安排30000步; steps 30000 instead of the step rule (HumanWAM bai 264cc1f)"
frs() {  # key data contract inloop cache   (FLASH from scratch, first_history frame0, code bai bf40b9df)
  W=$P/Humanoid_benchmark-bai-bf40b9d
  OUT=$P/flash-runs/$1-b512-f0-s30000
  A=(--policy flash --contract $3 --dataset $P/$2/data --steps 30000 --batch-size 512 --seed 42 --lr 1e-4 --warmup 500
     --workers 40 --log-every 50 --cache-dir $G/flash-cache/$5 --inloop-task $4 --inloop-code $G/eval-action-mse
     --protocol-exception "$Q_FR")
}
case $J in
  fm_a10v3)    fmc a10v3 a10-trolley-push-v3-6e410c5 hf-a10v3-b512 step-004000 87000 91000 a10v3c ;;
  fm_b8)       fmc b8 b8-table-wipe-v1-3b2e618 hf-b8-b512-cont-20261117 step-006000 60000 66000 b8c ;;
  fm_b6v7)     fmc b6v7 b6-pedal-bin-v7-64e19a4 b6v6p-fm_dit-b512-s12000 step-012000 52000 64000 b6v7c ;;
  fm_basketv2) fmc basketv2 BASKET basketv2-fm_dit-b512-s12000 step-012000 46000 58000 basketv2c
               A[5]=$P/$(python3 -c "import re;s=open('$G/eval-action-mse/hb_eval_common.py').read();print(re.search(r'\"basketv2\": \(P / \"([^\"]+)\"',s).group(1))") ;;
  fm_b7gv3)    OUT=$P/fmdit-runs/b7gv3-fm_dit-b512-s81000
               A=(--policy fm_dit --contract g1_sonic_cmd --dataset $P/b7-green-clothes-hamper-v3-81b2982/data --steps 81000 --batch-size 512 --seed 42
                  --workers 32 --log-every 50 --cache-dir /dev/shm/hb_fmdit_cache_b7gv3 --inloop-task b7gv3c --inloop-code $G/eval-action-mse
                  --protocol-exception "owner 2026-11-28: FM-DiT v1 base steps 58000 (HumanWAM bai 6c8e256); steps = ceil1000(58000 x 753.2 frames per episode / 544.33) = 81000 on B7 green v3 (HF 1abfa3fd = 81b2982b data); commanded hands (owner 2026-11-27)") ;;
  flash_a17)   foc flash a17cr4 flash a17-unscrew-bottle-cropped-v4-f710531 s12000 step-012000 40 ;;
  flash_a18)   foc flash a18cr4 flash a18-pour-water-cropped-v4-73fd522 s12000 step-012000 40 ;;
  ode_a17)     foc ode a17cr4 ode_mlp a17-unscrew-bottle-cropped-v4-f710531 s5000 step-005000 32 ;;
  ode_a18)     foc ode a18cr4 ode_mlp a18-pour-water-cropped-v4-73fd522 s5000 step-005000 32 ;;
  flash_a17f0) frs a17cr4 a17-unscrew-bottle-cropped-v4-f710531 h2_sharpa a17cr4 a17cr4 ;;
  flash_a18f0) frs a18cr4 a18-pour-water-cropped-v4-73fd522 h2_sharpa a18cr4 a18cr4 ;;
  flash_b8f0)  frs b8 b8-table-wipe-v1-3b2e618 g1_sonic_cmd b8c b8c ;;
  *) echo "unknown job $J"; exit 9 ;;
esac
