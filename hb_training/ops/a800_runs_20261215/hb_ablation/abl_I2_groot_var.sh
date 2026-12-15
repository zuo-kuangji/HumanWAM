#!/bin/bash
# Relay cmd item (2026-11-25, user 11-24): basket single-variable ablation, spec I2_groot_var.spec (lowest priority, always last)
H=$(dirname "$(realpath "$0")"); exec bash $H/abl_item.sh $H/I2_groot_var.spec
