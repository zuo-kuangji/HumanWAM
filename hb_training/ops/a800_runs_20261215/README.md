# A800 run scripts, 2026-11-20 to 2026-12-15

Launch, data preparation, registration and upload scripts that ran on the A800 cluster and were outside the hourly
sync. Paths below this directory are the paths under the cluster work directory; absolute cluster paths inside the
scripts are kept as they ran. These are records, not entry points: the protocol is `hb_training/REPRODUCIBILITY.md`.
Collected with `hb_training/ops/collect_a800_runs.py`.

- `control/gc20261129/notion/mix/groot_new9.sh` + `.tab`: GR00T N1.7 on the new tasks (steps per task in the tab).
- `control/gc20261129/notion/mix/fastwam_new12.sh` + `.tab`: FastWAM on the new tasks (steps and save points in the tab).
- `control/gc20261129/notion/mix/groot_c6v2_0*.sh`, `c6_div.py`: GR00T C6 v2 and its divergence check.
- `control/gc20261129/notion/mix/mix_runner.sh`, `plan-rank*`: the order in which the four nodes ran everything.
- `newtask*`, `newtrim*`, `*_prep_2026112*.sh`: dataset download, alignment, registration and checks.
- `hb_flash`, `hb_ode`, `hb_fmdit`, `hb_small`, `fmdit58-20261128`, `odeb7-20261128`, `b5c-20261128`: small-model pools
  (training code: Humanoid_benchmark `evaluation/baselines`).
- `hb_ablation`: single-variable comparison runs.
- `up_*.py`, `wait_up_*.sh`: uploads to Hugging Face with the check after upload.
- `control/stop_a12c_20261215.py`: FastWAM A12 was stopped by hand at step 16750 of 26000 on 2026-12-15 because the
  cluster was released; steps 15750 (lowest in-training nMSE) and 16000 are on Hugging Face.
