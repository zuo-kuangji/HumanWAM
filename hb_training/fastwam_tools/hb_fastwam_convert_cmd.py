"""2026-11-30 user: FastWAM G1 data with COMMANDED hands (rule 2026-11-27: every model learns the commands; hb_baselines
contract g1_sonic_cmd): action76 = action.motion_token 64 + teleop.inspire_left_hand_cmd 6 + teleop.inspire_right_hand_cmd 6;
state44 unchanged (29 body joints + MEASURED Inspire 6 + 6 + projected gravity 3). Everything else is hb_fastwam_convert.py
(profile g1): same episodes, media symlinks, per-episode stats recomputed on the new action.
Usage: hb_fastwam_convert_cmd.py <source data dir> <fresh output dir>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hb_fastwam_convert as C  # noqa: E402

CMD = ("teleop.inspire_left_hand_cmd", "teleop.inspire_right_hand_cmd")
raw, cams = C.SPEC["g1"]
C.SPEC["g1"] = (dict(raw, **{k: 6 for k in CMD}), cams)
_orig = C.map_rows


def map_rows(profile, c):
    act, st = _orig(profile, c)  # measured-hand action + the unchanged state (and its state[29:41] check)
    assert profile == "g1"
    act = np.concatenate([c["action.motion_token"], c[CMD[0]], c[CMD[1]]], 1)
    return act, st


C.map_rows = map_rows

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    C.main("g1", src, out)
    p = Path(out) / "meta/hb_fastwam_interface.json"
    d = json.loads(p.read_text())
    d.update(hands="commanded: action[64:76] = teleop.inspire_left_hand_cmd + teleop.inspire_right_hand_cmd "
                   "(hb_baselines contract g1_sonic_cmd); state[29:41] = measured Inspire state",
             converter="hb_fastwam_convert_cmd.py (2026-11-30)")
    p.write_text(json.dumps(d, indent=2) + "\n")
    print("HBFW_CMD_OK", out, flush=True)
