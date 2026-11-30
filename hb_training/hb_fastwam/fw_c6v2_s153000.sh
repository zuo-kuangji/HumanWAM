#!/bin/bash
# Relay cmd item (2026-11-30, user 11-29: FastWAM base 40000 x 2068.53 / 544.33 -> 153000, extra-long -> last; G1 commanded hands gate).
G=$(dirname "$(dirname "$(realpath "$0")")"); exec bash $G/hb_fastwam/fw_scaled.sh c6v2 g1 153000 122400 32161
