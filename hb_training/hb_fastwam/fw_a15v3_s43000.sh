#!/bin/bash
# Relay cmd item (2026-11-30, user 11-29: FastWAM base 40000 x 575.11 / 544.33 -> 43000; ckpt 80 % + last).
G=$(dirname "$(dirname "$(realpath "$0")")"); exec bash $G/hb_fastwam/fw_scaled.sh a15v3 h2 43000 34400 32160
