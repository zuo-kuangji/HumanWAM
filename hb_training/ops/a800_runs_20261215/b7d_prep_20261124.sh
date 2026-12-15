#!/bin/bash
# 2026-11-24 user: B7 black / green lead-in-dropped data for GR00T, Psi-Zero, FastWAM. CPU only.
# Markers in $L: cache|groot|psi0|fastwam-<task>.ok|.failed for task in b7td b7gtd
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/b7d-20261124
exec >> $L/prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT $(compgen -e | grep -E '^PET_')
declare -A SRC=([b7td]=$P/b7-black-clothes-hamper-leaddrop-619f342/data [b7gtd]=$P/b7-green-clothes-hamper-v2leaddrop-4d2c613/data)
declare -A NEP=([b7td]=100 [b7gtd]=421)
for T in b7td b7gtd; do
  [ -f $G/eval-action-mse/cache/$T/train10/meta.json ] && touch $L/cache-$T.ok || touch $L/cache-$T.failed
  if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py $T > $L/groot-prepare-$T.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/$T > $L/groot-verify-$T.log 2>&1) \
     && python3 $G/a37v3_groot_check.py $L/groot-verify-$T.log ${NEP[$T]} > $L/groot-check-$T.log 2>&1; then
    touch $L/groot-$T.ok; echo "$(date) GROOT_OK $T"
  else touch $L/groot-$T.failed; echo "$(date) GROOT_FAILED $T"; fi
  if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py --force $T > $L/psi0-prepare-$T.log 2>&1 \
     && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $T > $L/psi0-verify-$T.log 2>&1 \
     && grep -q VERIFY_OK $L/psi0-verify-$T.log; then
    touch $L/psi0-$T.ok; echo "$(date) PSI0_OK $T"
  else touch $L/psi0-$T.failed; echo "$(date) PSI0_FAILED $T"; fi
  F=$G/fastwam; E=$G/envs/fastwam/bin/python; D=$F/data/$T; TC=$F/text-cache/all
  EPARG=""; [ $T = b7td ] && EPARG="--episodes 100"
  (
    export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
    [ -f $D/meta/hb_fastwam_interface.json ] || $E $F/tools/hb_fastwam_convert.py g1 ${SRC[$T]} $D $EPARG || exit 1
    python3 - $D ${NEP[$T]} <<'PY' || exit 1
import json,sys; d=json.load(open(sys.argv[1]+'/meta/hb_fastwam_interface.json'))
assert d['state_dim']==44 and d['action_dim']==76 and d['profile']=='g1', d
assert int(d['episodes'])==int(sys.argv[2]), (d['episodes'], sys.argv[2])
info=json.load(open(sys.argv[1]+'/meta/info.json')); assert not any('vel' in k for k in info['features']), 'velocity feature'
print('IFACE_OK', d['episodes'], d['frames'])
PY
    cd $F/FastWAM && $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" || exit 1
    HB_FW_PROFILE=g1 HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-$T $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-g1.pt" > $L/fastwam-sample-$T.log 2>&1
    grep -q HBFW_SAMPLE $L/fastwam-sample-$T.log
  ) > $L/fastwam-prep-$T.log 2>&1 && { touch $L/fastwam-$T.ok; echo "$(date) FASTWAM_OK $T"; } || { touch $L/fastwam-$T.failed; echo "$(date) FASTWAM_FAILED $T"; }
done
touch $L/prep.done; echo "$(date) ALL_DONE"
