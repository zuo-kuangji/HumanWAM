#!/bin/bash
# 2026-11-30 user: FastWAM B8 data with commanded hands, then a 4000-step continuation (fastwam_cont_b8cmd.sh).
# CPU only. Log: $G/control/gc20261129/fwb8/prep.log
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; F=$G/fastwam; E=$G/envs/fastwam/bin/python; S=$G/control/gc20261129/fwb8
SRC=$P/b8-table-wipe-v1-3b2e618/data; D=$F/data/b8cmd
exec >> $S/prep.log 2>&1; date -u
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT $(compgen -e | grep -E "^PET_")
export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
cp $S/hb_fastwam_convert_cmd.py $F/tools/hb_fastwam_convert_cmd.py
# 1. convert
[ -f $D/meta/hb_fastwam_interface.json ] || nice -n 5 $E $F/tools/hb_fastwam_convert_cmd.py $SRC $D || { echo CONVERT_FAILED; exit 1; }
# 2. value checks against the source (contract g1_sonic_cmd) and data/b8
nice -n 5 $E $S/check_b8cmd.py $SRC $F/data/b8 $D $S/check.json || { echo CHECK_FAILED; exit 1; }
# 3. the FastWAM loader + augmentation on one sample (as fastwam_prep.sh did for every task)
cd $F/FastWAM && HB_FW_PROFILE=g1 HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-b8cmd nice -n 5 $E $F/tools/hb_fastwam_train.py \
  "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$F/text-cache/all" "model.action_dit_pretrained_path=$F/action-init-g1.pt" > $S/sample.log 2>&1
grep -E 'HB_FW_AUG|HBFW_|Error' $S/sample.log | cut -c1-600
grep -q HBFW_SAMPLE $S/sample.log || { echo SAMPLE_FAILED; exit 1; }
# 4. in-training MSE on the commanded-hand cache key (b8c, layout g1cmd) instead of the source's default b8 (measured)
I=$F/tools/hb_inloop_fastwam.py; cp -n $I $I.bak-20261130
grep -q HB_INLOOP_TASK $I || sed -i 's|        task = E.task_for_source(iface\["source"\])|        task = os.environ.get("HB_INLOOP_TASK") or E.task_for_source(iface["source"])  # 2026-11-30: b8cmd -> b8c (g1cmd)|' $I
grep -n 'HB_INLOOP_TASK' $I; grep -q '^import os\|^import .*\bos\b' $I && echo "os imported" || echo "WARN os not imported"
$E -c "import ast; ast.parse(open('$I').read()); print('inloop syntax ok')"
ls $G/eval-action-mse/cache/b8c/train10/meta.json
# 5. marker + note
cat > $D/meta/README_hb_cmd_hands.md <<'EOF'
# b8cmd: FastWAM B8 (A23 table wipe) with commanded hands (2026-11-30)

- Source: b8-table-wipe-v1-3b2e618/data (HF b8-table-wipe-expert-v1 @3b2e618), all 100 episodes, 61498 frames, 30 Hz,
  cameras ego_view + chest; identical to fastwam/data/b8 except the hand part of the action.
- action76 = action.motion_token 64 + teleop.inspire_left_hand_cmd 6 + teleop.inspire_right_hand_cmd 6 (the hb_baselines
  contract g1_sonic_cmd, user rule 2026-11-27: every model learns the commands). data/b8 had the measured Inspire state there.
- state44 unchanged: 29 body joints + measured Inspire 6 + 6 + projected gravity 3.
- Converter: fastwam/tools/hb_fastwam_convert_cmd.py; checks: control/gc20261129/fwb8/check.json (values equal the
  contract columns, state and motion_token equal data/b8, hand commands in [0, 1]).
- In-training MSE key: b8c (layout g1cmd), set by HB_INLOOP_TASK.
EOF
cp $S/check.json $D/meta/hb_cmd_hands_check.json
date -u > $D/meta/hb_cmd_hands.ok
echo "B8CMD_READY $(date -u)"
