#!/bin/bash
# Relay cmd item (2026-11-25, user 11-24): basket single-variable ablation, spec I3_psi0_ref.spec (lowest priority, always last)
H=$(dirname "$(realpath "$0")"); exec bash $H/abl_item.sh $H/I3_psi0_ref.spec
