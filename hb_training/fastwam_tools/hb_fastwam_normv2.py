"""2026-12-02 (owner, default for every FastWAM training from now on): normalization v2 for FastWAM, the rules of
Humanoid_benchmark bai 0b8175f6 `--norm v2` (FLASH / ODE / ACT), applied to FastWAM's own min/max statistics.

Why: FastWAM's min/max normalizer maps [min, max] to [-1, 1] for every dim whose training span is >= 1e-4. On A23 (B8)
the idle left hand's measured Inspire state spans 1.4e-4 .. 1.05e-3 and gravity z 5e-3, so a live deviation of 0.001
is amplified 2000 .. 14000 times and the input sits at the +-5 clamp, far outside the +-1 the model was trained on.

Rules (G1 profile; state44 = body 29 + measured hands 6 + 6 + gravity 3, action76 = SONIC token 64 + hands 6 + 6):
- hands by their physical range: Inspire openings / commands are [0, 1] -> state dims 29..40 and action dims 64..75
  use min 0, max 1 instead of the data min / max;
- hand and gravity dims whose training span (max - min) is < 0.02 are constants:
    state  -> min = max = training mean: FastWAM's normalizer then treats the dim as constant (span < 1e-4: scale 1,
              offset to the centre), so the input is the live value minus the training value, i.e. ~0, never amplified;
    action -> min = mean - 5e-5, max = mean + 5e-5: the target is 0 and the decoded output is the training value
              (model error divided by 2e4);
- body joints and the SONIC motion token are untouched; FastWAM already clamps normalized values to +-5.
Only global_min / global_max are changed (the run uses norm_default_mode min/max, use_stepwise_action_norm false);
the changed statistics are what the run saves as dataset_stats.json, so the deployment adapter (FastWAM_HB) and the
in-training MSE apply them from the checkpoint without code changes. The applied changes are written to
<work dir>/hb_norm_v2.json and printed as HBFW_NORM_V2.
H2 profiles are refused until their hand limits (H2 Sharpa URDF) are wired in. HB_FW_NORM=v1 keeps the old statistics.
"""
import json
import os

import numpy as np

SPAN = 0.02
ACT_HALF = 5e-5
G1 = dict(state_hands=range(29, 41), state_gravity=range(41, 44), action_hands=range(64, 76), sdim=44, adim=76)
_report = {}


def _arr(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().double().numpy().reshape(-1), "torch", x.dtype
    except ImportError:
        pass
    return np.asarray(x, dtype=np.float64).reshape(-1), "list", None


def _back(a, kind, dtype):
    if kind == "torch":
        import torch
        return torch.as_tensor(a).to(dtype)
    return a.tolist()


def apply(stats):
    prof = os.environ.get("HB_FW_PROFILE", "g1")
    if prof != "g1":
        raise SystemExit(f"hb_fastwam_normv2: profile {prof} not supported yet (set HB_FW_NORM=v1 to train with the old statistics)")
    changes = {"rules": "hands [0,1]; hand/gravity span < 0.02 -> constant (state min=max=mean; action mean +- 5e-5)",
               "state": [], "action": []}
    for grp, hands, grav, dim in (("state", G1["state_hands"], G1["state_gravity"], G1["sdim"]),
                                   ("action", G1["action_hands"], (), G1["adim"])):
        s = stats[grp]["default"]
        lo, kind, dt = _arr(s["global_min"])
        hi, _, _ = _arr(s["global_max"])
        mean, _, _ = _arr(s["global_mean"])
        assert lo.size == dim and hi.size == dim, (grp, lo.size, dim)
        for d in list(hands) + list(grav):
            span = hi[d] - lo[d]
            if span < SPAN:
                v = float(mean[d])
                new = (v, v) if grp == "state" else (v - ACT_HALF, v + ACT_HALF)
                why = "constant"
            elif d in hands:
                new, why = (0.0, 1.0), "hand physical range"
            else:
                continue
            changes[grp].append(dict(dim=d, rule=why, data_min=float(lo[d]), data_max=float(hi[d]), min=new[0], max=new[1]))
            lo[d], hi[d] = new
        s["global_min"], s["global_max"] = _back(lo, kind, dt), _back(hi, kind, dt)
    _report.update(changes)
    return stats


def install():
    if os.environ.get("HB_FW_NORM", "v2") == "v1":
        print("HBFW_NORM_V2 off (HB_FW_NORM=v1): native FastWAM min/max statistics", flush=True)
        return
    from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
    g0 = BaseLerobotDataset.get_dataset_stats

    def get_dataset_stats(self, *a, **k):
        st = apply(g0(self, *a, **k))
        try:
            from fastwam.utils import misc
            p = os.path.join(misc.get_work_dir(), "hb_norm_v2.json")
            with open(p, "w") as f:
                json.dump(_report, f, indent=1)
        except Exception as e:  # noqa: BLE001 - the report is informational
            print("HBFW_NORM_V2 report not written:", repr(e), flush=True)
        print("HBFW_NORM_V2", json.dumps({g: [(c["dim"], c["rule"][:5], round(c["data_max"] - c["data_min"], 6)) for c in _report[g]]
                                          for g in ("state", "action")}), flush=True)
        return st

    BaseLerobotDataset.get_dataset_stats = get_dataset_stats
    print("HBFW_NORM_V2 installed (hands [0,1], hand/gravity span < 0.02 constant)", flush=True)
