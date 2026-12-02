#!/bin/bash
# gq item (2026-12-02 owner): FastWAM A23 (B8 table wipe, commanded hands; data fastwam/data/b8cmd = b8-table-wipe-expert-v1
# @3b2e618, the version Notion uses) with normalization v2, from the base model, 6000 steps (owner: only A23, 6000 steps),
# all 32 A800, checkpoints every 1200 (kept: 60 % = 3600, 80 % = 4800, last = 6000), in-loop nMSE task b8c.
G=$(dirname "$(dirname "$(realpath "$0")")")
export HB_STEPS=6000 HB_SAVE=1200 HB_RUN=b8c-nv2-s6000 HB_INLOOP_TASK=b8c
exec bash $G/hb_fastwam/fastwam_task_nv2.sh b8cmd g1 32171
