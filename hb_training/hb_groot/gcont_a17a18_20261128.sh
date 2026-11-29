#!/bin/bash
# user 2026-11-28: GR00T A17/A18 continued 8000 steps from b512-trim3f step-004000 (total 12000), peak lr 1e-4 = the from-scratch peak, warm-up 5 %, weights only (fresh AdamW + schedule), 2 nodes x 8 x 32 each, saves 6400/8000 (= total 10400/12000). HumanWAM bai c371dc1.
G=$(dirname "$(dirname "$(realpath "$0")")")
export HB_LR=1e-4 HB_STEPS=8000 HB_SAVE=6400 HB_AUG_SEED=42
exec bash $G/hb_groot/groot_cont_pair_h2.sh a17cr4 a18cr4 32180 32181
