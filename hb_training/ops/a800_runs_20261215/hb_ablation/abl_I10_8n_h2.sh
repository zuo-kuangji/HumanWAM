#!/bin/bash
# Relay cmd item (2026-11-25, user 11-24): basket ablation E1 on 8 nodes, half h2 (one per cluster; lowest priority, always last)
H=$(dirname "$(realpath "$0")"); exec bash $H/abl_item8.sh
