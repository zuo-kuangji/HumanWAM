#!/bin/bash
# Relay cmd item (2026-11-25, user 11-24): basket single-variable ablation, spec I8_4n2_trio.spec (lowest priority, always last)
# 2026-11-26 20:5x: + the I9 ACT runs on GPUs 6/7 (need the NAS torch-home resnet18), + hb_ode/ode_fill.sh puts ODE-MLP runs on GPUs I8 leaves idle
H=$(dirname "$(realpath "$0")"); G=$(dirname "$H"); export TORCH_HOME=$G/torch-home
bash $G/hb_ode/ode_fill.sh $$ >> $G/hb_ode/fill-rank${RANK:-x}.log 2>&1 < /dev/null &
exec bash $H/abl_item.sh $H/I8_4n2_trio.spec
