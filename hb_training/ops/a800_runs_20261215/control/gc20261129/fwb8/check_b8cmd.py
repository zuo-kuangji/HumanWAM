"""Check FastWAM b8cmd against the source dataset and the measured-hand copy data/b8 (2026-11-30).
Usage: check_b8cmd.py <source data dir> <data/b8> <data/b8cmd> <out json>"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

src, old, new, outp = map(Path, sys.argv[1:5])
info = json.loads((new / "meta/info.json").read_text())
iface = json.loads((new / "meta/hb_fastwam_interface.json").read_text())
oinfo = json.loads((old / "meta/info.json").read_text())
eps = [json.loads(l) for l in (new / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
res = dict(episodes=len(eps), frames=0, action_dim=info["features"]["action"]["shape"][0],
           state_dim=info["features"]["observation.state"]["shape"][0], cmd_min=1e9, cmd_max=-1e9,
           max_abs_vs_contract=0.0, max_abs_state_vs_b8=0.0, max_abs_motion_token_vs_b8=0.0,
           frac_frames_hand_cmd_ne_measured=0.0, other_columns_equal=True, videos_link=str((new / "videos").resolve()))
ne = 0
for e in eps:
    i = e["episode_index"]
    rel = Path(info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i))
    tn, to, ts = pq.read_table(new / rel), pq.read_table(old / rel), pq.read_table(src / rel)
    a = np.asarray(tn["action"].to_pylist(), dtype=np.float64)
    s = np.asarray(tn["observation.state"].to_pylist(), dtype=np.float64)
    ao = np.asarray(to["action"].to_pylist(), dtype=np.float64)
    so = np.asarray(to["observation.state"].to_pylist(), dtype=np.float64)
    # hb_baselines contract g1_sonic_cmd: action = motion_token[0:64] + teleop.inspire_left_hand_cmd[0:6] + right[0:6]
    ref = np.concatenate([np.asarray(ts[k].to_pylist(), dtype=np.float64)[:, a0:a1] for k, a0, a1 in
                          (("action.motion_token", 0, 64), ("teleop.inspire_left_hand_cmd", 0, 6),
                           ("teleop.inspire_right_hand_cmd", 0, 6))], 1)
    res["frames"] += len(a)
    res["max_abs_vs_contract"] = max(res["max_abs_vs_contract"], float(np.abs(a - ref).max()))
    res["max_abs_state_vs_b8"] = max(res["max_abs_state_vs_b8"], float(np.abs(s - so).max()))
    res["max_abs_motion_token_vs_b8"] = max(res["max_abs_motion_token_vs_b8"], float(np.abs(a[:, :64] - ao[:, :64]).max()))
    res["cmd_min"] = min(res["cmd_min"], float(a[:, 64:].min()))
    res["cmd_max"] = max(res["cmd_max"], float(a[:, 64:].max()))
    ne += int((np.abs(a[:, 64:] - ao[:, 64:]).max(1) > 1e-6).sum())
    for k in tn.column_names:
        if k in ("action", "observation.state") or k not in to.column_names:
            continue
        if not tn[k].equals(to[k]):
            res["other_columns_equal"] = False
            res.setdefault("differing_columns", []).append(k)
res["frac_frames_hand_cmd_ne_measured"] = round(ne / max(1, res["frames"]), 4)
res["same_info_as_b8"] = {k: info.get(k) == oinfo.get(k) for k in ("total_episodes", "total_frames", "fps", "total_videos")}
res["interface"] = iface
ok = (res["episodes"] == 100 and res["frames"] == 61498 and res["action_dim"] == 76 and res["state_dim"] == 44
      and res["max_abs_vs_contract"] < 1e-6 and res["max_abs_state_vs_b8"] == 0.0 and res["max_abs_motion_token_vs_b8"] == 0.0
      and 0.0 <= res["cmd_min"] and res["cmd_max"] <= 1.0 and res["other_columns_equal"] and all(res["same_info_as_b8"].values()))
res["ok"] = bool(ok)
outp.write_text(json.dumps(res, indent=1))
print("B8CMD_CHECK", "OK" if ok else "FAIL", json.dumps(res)[:1500], flush=True)
sys.exit(0 if ok else 1)
