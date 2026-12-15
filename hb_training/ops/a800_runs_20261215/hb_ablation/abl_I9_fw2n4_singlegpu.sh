#!/bin/bash
# Relay cmd item (2026-11-25, user 11-24): basket single-variable ablation, spec I9_fw2n4_singlegpu.spec (lowest priority, always last)
# 11-25 18:4x: ACT runs need torchvision resnet18 weights; worker nodes cannot reach download.pytorch.org -> use the NAS torch-home copy
H=$(dirname "$(realpath "$0")"); export TORCH_HOME=$(dirname "$H")/torch-home; exec bash $H/abl_item.sh $H/I9_fw2n4_singlegpu.spec
