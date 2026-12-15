# Agent instructions for this repository

## Humanoid Benchmark training: read before scheduling, launching, continuing or uploading any training

Any task that trains, fine-tunes, continues or uploads a model on Humanoid Benchmark data must follow these files. This applies to every model (GR00T, Psi-Zero, FastWAM, π0.5, DiT4DiT, Delta Flow, ACT, …) and to every task, new or old.

1. **[`hb_training/REPRODUCIBILITY.md`](hb_training/REPRODUCIBILITY.md)** is the authoritative protocol. It covers:
   - seeds, batch and node layout, steps, learning-rate schedule and checkpoints for each model
   - data versions and episode rules
   - augmentation and proprioception
   - in-training MSE
   - what an upload must contain
   - the registry of exceptions
2. **[`hb_training/protocol.yaml`](hb_training/protocol.yaml)** holds the same values in machine-readable form.
3. **[`hb_training/check_protocol.py`](hb_training/check_protocol.py)** checks a run against the protocol. Run it on every finished run before you report or upload it.

Non-negotiable rules. Each one exists so that other researchers can reproduce our released checkpoints and results.

- **Align with the protocol in every respect it covers.** Same seed per model, global batch, gradient accumulation = 1, steps, learning-rate curve, augmentation spec v2, proprioception interface (G1 44 / H2 78, no joint velocity), cameras and data version.
  - Only an explicit user decision may change anything.
  - Record every deviation in REPRODUCIBILITY.md section 7, in `protocol.yaml` `exceptions`, in the run directory and in the uploaded `protocol.json`.
- **One training seed per model, never changed** (user 2026-11-27: the seed is uniform inside each model, kept on every task, rerun, resume and continuation; the goal is that every training and every evaluation of the benchmark is strictly reproducible).
  - GR00T 42, FastWAM 42, π0.5 42, DiT4DiT 42, Delta Flow 42, FLASH 42, ODE-MLP / ODE-DiT 42, **FM-DiT v1 and v2 42** (FM-DiT v1 from 2026-11-27; its older seed-0 folders stay as recorded), Psi-Zero 292285 (its upstream's official value); ACT and DP (the collaborator's hb_baselines code) 0.
  - Runs already trained on another seed are not retrained: they stay, with their seed recorded (REPRODUCIBILITY.md section 2 and 7).
  - The augmentation random stream is seeded from the training seed (`HB_AUG_SEED`) in every training entry; hb_baselines does it for every model from Humanoid_benchmark bai `b4b94d29` (REPRODUCIBILITY.md section 3).
  - A new model uses 42 (or its upstream's official seed when upstream fixes one) and keeps it on every training.
- **ACT trains only with the hb_baselines code** of `github.com/zuo-kuangji/Humanoid_benchmark` (`evaluation/baselines/train.py --policy act`; REPRODUCIBILITY.md section 4.5). `hb_training/hb_act/` in this repository is retired (user, 2026-11-24): its entry exits unless `HB_ALLOW_RETIRED_ACT=1` is set to reproduce the old `epoch-NNN` releases.
- **Register in-training MSE before the run starts**: `eval-action-mse/hb_eval_common.py` `TASKS` plus the `train10` cache. Do not substitute post-hoc MSE runs.
- **Watch the in-training MSE while a run trains; stop early once it has plateaued** (user 2026-11-29: 「训练中实时关注着MSE，如果MSE已经在足够长的时间内趋于平缓，明显不再降了，就可以早停，保存MSE最低的checkpoint。」). Criterion for every model (final, user 2026-11-29): the in-training MSE is measured every 250 steps; warm-up measurements are not counted; stop after 6 consecutive measurements (1500 steps) that do not go below the lowest so far (the first version of that day, 3 in a row: 「这个不要一次就停吧，每 250 步看一次，连续3次 MSE都没有下降的话，就停，保留MSE 最低的存档。」, is superseded); keep (and evaluate, upload) the checkpoint with the lowest in-training MSE. Record the early stop (step, why, the MSE curve) in the run directory, REPRODUCIBILITY.md section 7 and the uploaded `protocol.json`. Models whose in-training MSE scores raw weights without EMA (GR00T, Psi-Zero) jitter 10-15 % between measurements; user 2026-11-29 asked for a reasonable rule for them (那确实别着急停，你觉得连续几次合适，对这种没带EMA的、抖动偏大的，你取一个合理的做法): measurements during warm-up are not tracked (the lowest-so-far starts after warm-up) and the run stops after 6 consecutive measurements (1500 steps) without a new lowest. Replay of the 8 continuation curves: the 3-in-a-row rule would have stopped Psi-Zero A17 at 2500 (its best then 3.6 x the final best) and A18 at 5000 (1.85 x); ignoring warm-up with 4 or more never stops falsely. User 2026-11-29 (也都改为不计 warm-up，连续 6 次不创新低才停吧，对齐大模型那边): the EMA models (FLASH, ODE, FM-DiT, ...) use the same rule, so every model now skips warm-up and stops after 6 consecutive measurements without a new lowest (replay: the EMA ODE A17 would have stopped at 8750 under 3-in-a-row, its best then 1.38 x the final best).
- **Current training defaults (user 2026-11-28..30; REPRODUCIBILITY.md section 1, `protocol.yaml` `interface`)**:
  - Steps = ceil to 1000 of (base x the training data's mean frames per episode / 544.33, A20 basket v2); bases GR00T / Psi-Zero 20000, FastWAM 40000, FM-DiT v1 58000, FLASH 32000 (12000 until 2026-12-15), ODE 5000, ACT 4000; every task scales, shorter ones down too, no floor (`step_rule`).
  - Checkpoints: small models 6 evenly spread; big models started from 2026-11-30 save ~60 % and ~80 % (rounded to 1000) and the last step, plus a best checkpoint in the second half of the run (each new lowest in-training MSE overwrites it); an early stop keeps the best one (`save_rule.large_models_20261130`).
  - A fixed-step stop on the original curve is `evaluation/baselines/train.py --stop-at TOTAL` (Humanoid_benchmark main 0343aa5c, from bai 39f9b83a); FM-DiT v1 basket v2 / B6 v7 / B8 / A10 v3 / B7 green v3 stop at total 50000 (user 2026-11-30, section 7 exception).
  - Train only on 3-factor stall-trimmed data (`data_trim_rule`); small models queue before big models, the very long big-model runs last (`queue_order_rule`).
- **Upload to a new HF sub-directory.** Never overwrite a published directory, never upload resume state, and include the full config, normalization stats, logs, in-loop MSE and the code snapshot.
- **Keep the node / GPU / per-GPU-batch layout and `num_workers` recorded in the protocol.** They change data sharding and random streams.
- **When a new decision changes the protocol**, update REPRODUCIBILITY.md and protocol.yaml in the same commit.

Training-code details live in [`hb_training/README.md`](hb_training/README.md), augmentation in [`hb_training/docs/augmentation_v2.md`](hb_training/docs/augmentation_v2.md), and H2 task guides in [`hb_training/docs/h2/`](hb_training/docs/h2/).
