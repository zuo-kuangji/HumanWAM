#!/bin/bash
# 2026-11-29 user: tail tasks on 3-factor stall-trimmed data only: A15 v3 (a15-hitting-nail @139187e6, H2 + Sharpa, 150 ep) and
# C6 v2 (c6-bathroom-door-fetch-expert-v1 @4d1182b2, G1, commanded hands). Same flow as newtask_prep_20261128.sh: download
# (company gateway in-process, no Xet, sizes checked), align (A15 vs A17 cropped-v4, C6 vs the old C6; trim record required),
# register, in-loop MSE train10 caches, FLASH preflight (hb_baselines data check), GR00T / Psi-Zero / FastWAM views.
# c6v2: Psi-Zero view only for now (GR00T / FastWAM have no G1 commanded-hand layout yet; added before their C6 runs).
# CPU only, nice. Markers in $L, all.done at the end.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z; G=$P/policies-20261109
L=$G/newtask-20261129; N=$G/newtrim-20261127
mkdir -p $L; exec >> $L/prep.log 2>&1; echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK $(compgen -e | grep -E '^PET_')
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
# key repo rev-prefix localdir prof cam1 cam2 refdir contract flash-steps
cat > $L/tasks.txt <<'EOT'
a15v3 a15-hitting-nail 139187e6 a15-hitting-nail-v3-139187e h2 head chest a17-unscrew-bottle-cropped-v4-f710531 h2_sharpa 13000
c6v2 c6-bathroom-door-fetch-expert-v1 4d1182b2 c6-bathroom-door-fetch-v2-4d1182b g1 ego_view chest c6-bathroom-door-fetch-v1-3afba69 g1_sonic_cmd 46000
EOT
while read -r K R V D PR C1 C2 OLD CON FS; do
  [ -f $L/download-$K.ok ] && continue; rm -f $L/download-$K.failed
  ( $G/envs/psi0/bin/python $N/dl.py $P/$D humanoid-benchmark/$R $V $C1 $C2 > $L/download-$K.log 2>&1 \
      && touch $L/download-$K.ok || touch $L/download-$K.failed ) &
done < $L/tasks.txt
wait; echo "$(date) downloads: $(ls $L | grep -E 'download-.*\.(ok|failed)' | tr '\n' ' ')"
while read -r K R V D PR C1 C2 OLD CON FS; do
  [ -f $L/download-$K.ok ] || continue
  python3 $L/align.py $P/$D/data $P/$OLD/data $K $PR > $L/align-$K.log 2>&1 && touch $L/align-$K.ok || touch $L/align-$K.failed
done < $L/tasks.txt
python3 $L/register.py $G > $L/register.log 2>&1 && touch $L/register.ok || touch $L/register.failed
B=$P/Humanoid_benchmark-bai-bf40b9d
while read -r K R V D PR C1 C2 OLD CON FS; do
  [ -f $L/align-$K.ok ] && [ -f $L/register.ok ] || continue
  [ -f $G/eval-action-mse/cache/$K/train10/meta.json ] || ( cd $G/eval-action-mse && LD_LIBRARY_PATH=$G/envs/groot-py312/lib/hbstub:$LD_LIBRARY_PATH nice -n 5 $G/envs/groot-py312/bin/python build_cache.py $K train10 --workers 6 > $L/cache-$K.log 2>&1 )
  if [ -f $G/eval-action-mse/cache/$K/train10/meta.json ]; then touch $L/cache-$K.ok; else touch $L/cache-$K.failed; continue; fi
  ( cd $B && CUDA_VISIBLE_DEVICES="" nice -n 10 $G/envs/hb-baselines/bin/python -I evaluation/baselines/train.py --policy flash --contract $CON --dataset $P/$D/data \
      --out $L/flash-preflight-$K --steps $FS --batch-size 512 --workers 8 --cache-dir $G/flash-cache/$K --device cpu \
      --inloop-task $K --inloop-code $G/eval-action-mse --preflight-only ) > $L/flash-pre-$K.log 2>&1 && touch $L/flash-$K.ok || touch $L/flash-$K.failed &
done < $L/tasks.txt
declare -A SRC=([a15v3]=a15-hitting-nail-v3-139187e [c6v2]=c6-bathroom-door-fetch-v2-4d1182b)
declare -A CAMS=([a15v3]=head,chest [c6v2]=ego_view,chest)
nep() { python3 -c "import json;print(json.load(open('$P/${SRC[$1]}/data/meta/info.json'))['total_episodes'])"; }
groot_lane() {
  for k in a15v3; do
    [ -f $L/cache-$k.ok ] || { touch $L/groot-$k.failed; continue; }
    [ -f $L/groot-$k.ok ] && continue; rm -f $L/groot-$k.failed; n=$(nep $k)
    if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1; cd $G/hb_groot && nice -n 5 python prepare_groot_data.py $k > $L/groot-prepare-$k.log 2>&1 && nice -n 5 python verify_groot_cpu.py $G/groot-data/$k > $L/groot-verify-$k.log 2>&1) \
       && python3 $G/newtrim_big_check.py groot $L/groot-verify-$k.log $n h2 > $L/groot-check-$k.log 2>&1; then
      touch $L/groot-$k.ok; echo "$(date) GROOT_OK $k"
    else touch $L/groot-$k.failed; echo "$(date) GROOT_FAILED $k"; fi
  done
}
psi0_lane() {
  for k in a15v3 c6v2; do
    [ -f $L/cache-$k.ok ] || { touch $L/psi0-$k.failed; continue; }
    [ -f $L/psi0-$k.ok ] && continue; rm -f $L/psi0-$k.failed
    if nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --cams ${CAMS[$k]} --force $k > $L/psi0-prepare-$k.log 2>&1 \
       && nice -n 5 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $k > $L/psi0-verify-$k.log 2>&1 && grep -q VERIFY_OK $L/psi0-verify-$k.log; then
      touch $L/psi0-$k.ok; echo "$(date) PSI0_OK $k"
    else touch $L/psi0-$k.failed; echo "$(date) PSI0_FAILED $k"; fi
  done
}
fastwam_lane() {
  F=$G/fastwam; E=$G/envs/fastwam/bin/python; TC=$F/text-cache/all
  export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
  for k in a15v3; do
    [ -f $L/cache-$k.ok ] || { touch $L/fastwam-$k.failed; continue; }
    [ -f $L/fastwam-$k.ok ] && continue; rm -f $L/fastwam-$k.failed; D=$F/data/$k; n=$(nep $k)
    ( [ -f $D/meta/hb_fastwam_interface.json ] || nice -n 5 $E $F/tools/hb_fastwam_convert.py h2 $P/${SRC[$k]}/data $D || exit 1
      python3 $G/newtrim_big_check.py fastwam $D $F/data/a17cr4 $n || exit 1
      cd $F/FastWAM && nice -n 5 $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" || exit 1
      HB_FW_PROFILE=h2 HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-$k nice -n 5 $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-h2.pt" > $L/fastwam-sample-$k.log 2>&1
      grep -q HBFW_SAMPLE $L/fastwam-sample-$k.log ) > $L/fastwam-prep-$k.log 2>&1 && { touch $L/fastwam-$k.ok; echo "$(date) FASTWAM_OK $k"; } || { touch $L/fastwam-$k.failed; echo "$(date) FASTWAM_FAILED $k"; }
  done
}
groot_lane & psi0_lane & fastwam_lane &
wait; touch $L/all.done; echo "$(date) ALL_DONE: $(ls $L | grep -E '\.(ok|failed)$' | tr '\n' ' ')"
