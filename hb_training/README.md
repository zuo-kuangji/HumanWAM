# hb_training：Humanoid Benchmark 多模型训练适配

> **当前训练规范以 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) + [`protocol.yaml`](protocol.yaml) 为准（2026-11-23 起）。**开训前逐项对照，训完运行 [`check_protocol.py`](check_protocol.py)。下文「训练设置」是 2026-11-10 的历史记录，其中 20 epoch、batch 696、按显存取最大 batch 等均已废止。

本目录存放 Humanoid Benchmark 任务在阿里云 PAI DLC（4 节点 × 8 张 A800）上训练用的适配代码。内容同步自训练节点上的 `$G = …/preflight-20261104T1648Z/policies-20261109`，同步时间 2026-11-10。

## 大模型存档与 best（2026-11-30 用户，REPRODUCIBILITY.md 存档行 / protocol.yaml save_rule.large_models_20261130）

- 只在约 60%、约 80%（取到 1000 的倍数）和最后一步存训练存档；过了总步数一半后，训练中 nMSE 每创一次新低就另存一份只含权重的 best（只留最新一个），早停时保留、评估、上传的就是 best。
- 设置写在集群的 `$G/control/save-override/<模型>-<任务>`：GR00T 为「间隔 保留数 [列表]」，例如 `1000 4 [13000, 18000, 22000]`；Ψ0 为「回退间隔 保留数 [列表]」，例如 `7700 4 [46000, 62000, 77000]`。没有这个文件的训练照旧按间隔存档。
- GR00T：`hb_groot/hb_save_policy.py`。`groot_pair2x32_h2_scaled.sh` 读设置文件并导出 `HB_SAVE_LIST`，`hb_launch.py` 据此给 Gr00tTrainer 加回调：只在列表步数存档；best 存到 `production/best`（`hb_best.json`、`logs/best-saves.jsonl`）。
- Ψ0：`hb_psi0/hb_save_policy_psi0.py`，由 `hb_train.py` 安装：替换 `should_save_training_checkpoint`，把 `max_checkpoints_to_keep` 提到保留数，best 用 `accelerator.save_model` 存到 `psi0-runs/<任务>/<标签>/best`。`hb_args.py` 从设置文件读回退间隔。
- 两者都只看各节点合并后的 nMSE 作判断，所有节点结论一致；best 保存失败只记日志，不中断训练。早停程序（集群 `$G/control/earlystop/es_watch.py`）对登记了 `best_dir` 的训练优先保留 best。
- 回退：没装上时日志会出现 `HB_SAVE policy NOT installed`，训练按设置文件里的间隔存档（GR00T 最多留 4 个）。
- 验证状态（2026-11-30）：GR00T 回调在 CPU 小模型上测过；Ψ0 的逻辑有单元测试，并在真实环境里做过导入检查；GPU 上的实际存档还没验证。

## 模型与上游代码

| 目录 | 模型 | 上游代码（HumanWAM 子模块） |
|---|---|---|
| `hb_pi05` | π0.5 | `third_party/openpi` @ `215abfb` |
| `hb_psi0` | Psi-Zero | `third_party/Psi0` @ `cda3fdf` |
| `hb_dit4dit` | DiT4DiT | `third_party/DiT4DiT` @ `66a6f3a` |
| `hb_groot` | GR00T N1.7 | `third_party/Isaac-GR00T` @ `7aa0bca` |
| `hb_deltaflow` | ImageWAM Delta Flow | 分支 `wholebody-deltaflow-training-20261027` @ `9cb38e1`，加上 `hb_deltaflow/code/` 下的改动 |

- 这些适配是在 HumanWAM `c76527b` 上开发并验证的。
- 本分支基于 `main` 的 `c10b67c`，上表四个子模块在这两个提交里固定的版本完全相同。

## 任务与数据

| 任务 | 机器人 | 说明 |
|---|---|---|
| B6 丢垃圾 | G1 | v5t7 数据共 149 条，只取固定的前 100 条（episode 0–99） |
| A3 开冰箱门 | G1 | |
| A7 关橱柜门 | G1 | |
| A18 倒水 | H2 | |

每个任务都是 100 条。

## 训练设置（2026-11-10 历史记录，已被 REPRODUCIBILITY.md 取代）

- **π0.5、Psi-Zero、DiT4DiT、GR00T**：
  - 训 20 个 epoch，第 10、20 个 epoch 各存一次 checkpoint；
  - 自动探测显存，batch 取能放下的最大值；
  - 续训状态（优化器、调度器、RNG）只保留最新一个 checkpoint 的。
- **Delta Flow**：训 40 个 epoch。
- **本体输入不含关节速度**（2026-11-10 用户规定，适用于所有模型和以后所有训练）：G1 为 44 维（29 关节 + 12 双手 + 3 重力），H2 为 78 维（75 关节 + 3 重力）。Delta Flow 以 HF `humanoid-benchmark/b6-imagewam-deltaflow76` 的 `real30-from-sim60-20261108` 为准（proprio_dim 44、velocity_channels 为空）。
- **本体两层原则**（2026-11-10 晚用户确认）：benchmark 接口层所有模型一致，都输入 G1 44 维 / H2 78 维原始 state，不含关节速度；模型内部预处理按各自官方配方。DiT4DiT 按原生 G1 配方对关节角做 sin/cos（G1 73 维、H2 153 维，chain hb1110n，每卡 batch 2）。Delta Flow G1 的 `wholebody_delta.py` 用参照版本 real30-from-sim60-20261108 的 state44 副本。
- **GR00T / π0.5 重训**（2026-11-10 21:45）：全局 batch 696（每卡 87 × 8），每个训练只占一个节点，四节点并行。任务池见 `hb_pool.sh` 和 `pools/b696/jobs.txt`，单节点脚本为 `groot_single.sh` 和 `pi05_single.sh`。
- **新任务 trolley**：HF humanoid-benchmark/trolley-push-expert-v1@ef9024a，取固定的前 100 条（共 103 条）。
- **ACT**（`hb_act/`，**2026-11-24 起退役**）：用 Psi0 自带的 LeRobot ACT，复用 Psi-Zero 的数据视图和 v2 增强，原生 ColorJitter 关闭。以后所有 ACT 训练改用 `zuo-kuangji/Humanoid_benchmark` 的 hb_baselines（`evaluation/baselines/train.py --policy act`），见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md) 第 4.5 节。
- **节点管家**（`hb_nodectl.sh`，每个节点常驻一个）：在 `$G/control/kill-<id>.req` 写入请求，四个节点同时停训；队列处于两项之间且 GPU 被占用超过 2 分钟时，自动清理残留进程。
- **batch**：每个模型都用显存允许的最大每卡 batch，峰值显存不超过 92%。GR00T 从 320 往下试（输出在 `groot-runs-bmax/`），DiT4DiT 从 64 往下试。
- **数据增强**：统一用 Humanoid Benchmark 数据增强规范 v2，各模型原生的图像增强全部关闭。
  - 实现：`hb_groot/hb_aug_v2.py`（`hb_pi05` 里有一份相同的拷贝）；
  - 规范说明：`hb_groot/TRAINING_DEFAULTS_v2.md`。

## 运行方式

1. **部署**：脚本是按 `$G` 的目录结构写的。部署时把 `hb_*`、`hb_relay.sh` 和 `setup/*` 都复制到 `$G` 顶层。
2. **环境**：
   - 每个模型的 Python 环境由各自的 `build_env.sh` 建在 `$G/envs/<name>`；
   - 基础镜像为 PAI `pytorch:2.6.0-gpu-py312-cu124-ubuntu22.04-accl`；
   - GR00T 用的是镜像自带的 `/usr/local/bin/python3.12`；它需要的 ffmpeg 系统库，`groot_node.sh` 发现缺少时会自动用 apt 安装。
3. **每个模型的流程**：
   1. 数据准备：`prep_all.sh` 或 `prepare*.py`；
   2. CPU 验证：`verify_cpu.py`；
   3. 正式训练：`*_chain.sh` / `*_node.sh`。
4. **队列**：
   - 4 个节点各跑一个 `hb_relay.sh`，按顺序执行 `$G/relay/queue.txt` 里的条目；
   - 条目有三种：`pi05 <task>`、`psi0 <task>`、`cmd <script>`；
   - 当时的队列见 `relay_queue.txt`；
   - 不要原地编辑正在运行的 `hb_relay.sh`（bash 是边读边执行的）。新增模型请写 `cmd` 包装脚本，例如 `groot_<task>.sh`、`dit4dit_<task>.sh`、`deltaflow_<task>.sh`。

## setup/

| 文件 | 用途 |
|---|---|
| `download_bases.py` | 下载基座权重 |
| `fetch_public.py` | 下载公开模型 |
| `download_gated.py` | 下载 gated 模型，令牌从标准输入读 |
| `dl_lerobot_pi05.py` | 下载 π0.5 基座 |
| `pdl.py` | 分段并行下载 GitHub release |
| `fa_fetch.sh` | 下载 flash-attn wheel |
| `groot_env.sh`、`groot_prep_run.sh` | GR00T 的环境与数据准备 |
| `deltaflow_prep_and_queue.sh` | Delta Flow 数据准备并加入队列 |

## 令牌

- 需要令牌的是两个 gated 模型：`nvidia/Cosmos-Reason2-2B`（GR00T 用）和 `nvidia/Cosmos-Predict2.5-2B`（DiT4DiT 用）。
- 下载时从 master-0 容器本地盘的 `/root/.hb-secrets/hf_token`（仅 root 可读）或标准输入读取令牌。
- 本仓库和 NAS 上都不存放令牌。

## Delta Flow 代码改动（`hb_deltaflow/code/`）

| 目录 | 对应任务 | 训练时用的完整代码副本 |
|---|---|---|
| `code/g1/` | B6、A3、A7 | `$G/deltaflow-runs/HumanWAM` |
| `code/h2/` | A18 | `$G/deltaflow-runs/HumanWAM-h2` |

- 两个目录里只放相对 `9cb38e1` 新增或修改的文件，保留原来的相对路径。
- 各目录下的 `deltaflow-code.json` 记录了改动说明和文件的 sha256。
- 完整代码副本由 `prepare_deltaflow.py`、`prepare_deltaflow_a18.py` 从此前的 B6、A18 训练目录复制并打补丁生成。
