#!/bin/bash
# 2026-11-27 user: GR00T / Psi-Zero / FastWAM data views for the newest pause-trim data (big three at the end of the A800 queue).
# Data already downloaded / aligned / in-loop cache built by newtrim_prep_20261127.sh. CPU only, nice 15, three lanes in parallel.
# Markers in $L: groot|psi0|fastwam-<key>.ok|.failed, big.done when every lane finished.
P=/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z
G=$P/policies-20261109; L=$G/newtrim-20261127
exec >> $L/big-prep.log 2>&1
echo "$(date) start"
unset RANK WORLD_SIZE MASTER_ADDR LOCAL_RANK MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK
declare -A SRC=([a3v4p]=a3-fridge-open-v4p-fe89f5b [a7v4p]=a7-cabinet-close-v4p-d3ec805 [b1v2p]=b1-riceball-microwave-v2-30hz-p-276ceb9 [a14cr5]=a14-screw-bulb-cropped-v5-33beae7 [a17cr4]=a17-unscrew-bottle-cropped-v4-f710531 [a18cr4]=a18-pour-water-cropped-v4-73fd522)
declare -A PROF=([a3v4p]=g1 [a7v4p]=g1 [b1v2p]=g1 [a14cr5]=h2p [a17cr4]=h2 [a18cr4]=h2)
declare -A REF=([a3v4p]=a3v4 [a7v4p]=a7v4 [b1v2p]=b1v2 [a14cr5]=a14cr3 [a17cr4]=a17cr2 [a18cr4]=a18cr2)
KEYS="a3v4p a7v4p b1v2p a14cr5 a17cr4 a18cr4"
nep() { python3 -c "import json;print(json.load(open('$P/${SRC[$1]}/data/meta/info.json'))['total_episodes'])"; }

groot_lane() {
  for k in $KEYS; do
    [ -f $L/groot-$k.ok ] && continue; rm -f $L/groot-$k.failed; n=$(nep $k)
    if (E=$G/envs/groot-py312; export LD_LIBRARY_PATH=$E/lib/hbstub:$LD_LIBRARY_PATH PATH=$E/bin:$PATH PYTHONPATH=$G/HumanWAM/third_party/Isaac-GR00T:$G/hb_groot HF_HOME=$G/hf-home HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1; cd $G/hb_groot && nice -n 15 python prepare_groot_data.py $k > $L/groot-prepare-$k.log 2>&1 && nice -n 15 python verify_groot_cpu.py $G/groot-data/$k > $L/groot-verify-$k.log 2>&1) \
       && if [ ${PROF[$k]} = g1 ]; then python3 $G/a37v3_groot_check.py $L/groot-verify-$k.log $n > $L/groot-check-$k.log 2>&1 && grep -qF "['video.chest', 'video.ego_view']" $L/groot-check-$k.log
          else python3 $G/newtrim_big_check.py groot $L/groot-verify-$k.log $n ${PROF[$k]} > $L/groot-check-$k.log 2>&1; fi; then
      touch $L/groot-$k.ok; echo "$(date) GROOT_OK $k"
    else touch $L/groot-$k.failed; echo "$(date) GROOT_FAILED $k"; fi
  done
}

psi0_lane() {
  for k in $KEYS; do
    [ -f $L/psi0-$k.ok ] && continue; rm -f $L/psi0-$k.failed; X=""; [ ${PROF[$k]} != g1 ] && X="--cams head,chest"
    if nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/prepare_data.py $X --force $k > $L/psi0-prepare-$k.log 2>&1 \
       && nice -n 15 $G/envs/psi0/bin/python $G/hb_psi0/verify_cpu.py --task $k > $L/psi0-verify-$k.log 2>&1 && grep -q VERIFY_OK $L/psi0-verify-$k.log; then
      touch $L/psi0-$k.ok; echo "$(date) PSI0_OK $k"
    else touch $L/psi0-$k.failed; echo "$(date) PSI0_FAILED $k"; fi
  done
}

fastwam_lane() {
  F=$G/fastwam; E=$G/envs/fastwam/bin/python; TC=$F/text-cache/all
  export FASTWAM_SRC=$F/FastWAM DIFFSYNTH_MODEL_BASE_PATH=$F/models DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HB_AUG_DIR=$G/hb_groot
  for k in $KEYS; do
    [ -f $L/fastwam-$k.ok ] && continue; rm -f $L/fastwam-$k.failed; D=$F/data/$k; p=${PROF[$k]}; n=$(nep $k)
    ( [ -f $D/meta/hb_fastwam_interface.json ] || nice -n 15 $E $F/tools/hb_fastwam_convert.py $p $P/${SRC[$k]}/data $D || exit 1
      python3 $G/newtrim_big_check.py fastwam $D $F/data/${REF[$k]} $n || exit 1
      cd $F/FastWAM && nice -n 15 $E scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4 model.redirect_common_files=false "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" || exit 1
      HB_FW_PROFILE=$p HB_DATA_SAMPLE=1 HB_SAMPLE_WORKDIR=/tmp/hbfw-sample-$k nice -n 15 $E $F/tools/hb_fastwam_train.py "data.train.dataset_dirs=[\"$D\"]" "data.train.text_embedding_cache_dir=$TC" "model.action_dit_pretrained_path=$F/action-init-$p.pt" > $L/fastwam-sample-$k.log 2>&1
      grep -q HBFW_SAMPLE $L/fastwam-sample-$k.log ) > $L/fastwam-prep-$k.log 2>&1 && { touch $L/fastwam-$k.ok; echo "$(date) FASTWAM_OK $k"; } || { touch $L/fastwam-$k.failed; echo "$(date) FASTWAM_FAILED $k"; }
  done
}

groot_lane & A=$!; psi0_lane & B=$!; fastwam_lane & C=$!
wait $A $B $C; touch $L/big.done; echo "$(date) ALL_DONE"
