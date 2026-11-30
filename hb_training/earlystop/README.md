# earlystop：训练中 MSE 早停看守程序（集群 A800）

集群上的原件在 `$G/control/earlystop/`（`$G = …/preflight-20261104T1648Z/policies-20261109`），这里是 2026-11-30 的副本，路径按集群写死。

- `es_watch.py`：master-0 上常驻（`setsid nohup python3 es_watch.py &`），每 5 分钟读一次 `runs.json`，检查每个在训的 run 的 `inloop-mse.jsonl`。
  - 判据见 REPRODUCIBILITY.md：每 250 步测一次，不计 warm-up，连续 `patience` 次（所有模型都是 6）不创新低就停。
  - 停训通过 nodectl 的 `control/kill-<id>.req` 执行；可选写完成标记（`write_markers`），防止被重新续训；并写 `<run>/early_stop.json`。
  - 保留哪个存档：登记了 `best_dir` 的 run（2026-11-30 起的大模型），只要 best 存在（`hb_best.json`，见 `../README.md`「大模型存档与 best」），就保留 best；否则从现有存档里挑 nMSE 最低（或最接近评估点）的那个。不删任何文件。
- `mk_runs.py`：生成 `runs.json`，即要看守的 run 列表。每个 run 记录 root、jsonl / 存档的 glob、完成标记、patience、warmup_steps、best_dir、停训命令的正则。`python3 mk_runs.py runs.json.new && mv runs.json.new runs.json`；看守程序每轮重读，加 run 不用重启。改 `es_watch.py` 本身后要按 PID 重启。
