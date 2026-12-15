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
    action -> min = mean - 1e-4, max = mean + 1e-4: the target is 0 and the decoded output is the training value
              (model error divided by 1e4); if the dim is not exactly constant (span >= 1e-6; H2 only so far) +- 0.02 instead;
- body joints and the SONIC motion token are untouched; FastWAM already clamps normalized values to +-5.
Only global_min / global_max are changed (the run uses norm_default_mode min/max, use_stepwise_action_norm false);
the changed statistics are what the run saves as dataset_stats.json, so the deployment adapter (FastWAM_HB) and the
in-training MSE apply them from the checkpoint without code changes. The applied changes are written to
<work dir>/hb_norm_v2.json and printed as HBFW_NORM_V2.
H2 profiles (2026-12-12; state78 = body 31 + Sharpa 44 + gravity 3, action75 = body_target 31 + hand targets 44, h2p + planner 7):
the same rules, the hand range is each Sharpa joint's URDF limit matched by joint name through the source dataset's
meta/info.json (table copied from Humanoid_benchmark evaluation/baselines/norm_v2.py, URDF sha256 9b00c1df...).
HB_FW_NORM=v1 keeps the old statistics.
2026-12-15: the half width was 5e-5 until now. Around a command of 1.0, float32 makes 1 +- 5e-5 only 9.9957e-5 wide, below
FastWAM's 1e-4 cutoff, so the dim was centred but not scaled: the target was still 0, but the model's output error was
added to the idle hand's command at full size. With 1e-4 the width is 2e-4 and the rule works for every command in [0, 1].
The training target is 0 either way, so a checkpoint trained before needs no retraining: widening these dims in its own
dataset_stats.json to mean +- 1e-4 has the same effect at deployment.
"""
import json
import os

import numpy as np

SPAN = 0.02
ACT_HALF = 1e-4  # half width of a constant command; see 2026-12-15 above
SHARPA_JOINT_LIMITS = {
    'thumb_CMC_FE': (-0.1745, 1.9199),
    'thumb_CMC_AA': (-0.3491, 0.3491),
    'thumb_MCP_FE': (-0.5236, 1.3963),
    'thumb_MCP_AA': (-0.3491, 0.3491),
    'thumb_IP': (0.0, 1.7453),
    'index_MCP_FE': (-0.17453293, 1.5708),
    'index_MCP_AA': (-0.3491, 0.3491),
    'index_PIP': (0.0, 1.7453),
    'index_DIP': (0.0, 1.3963),
    'middle_MCP_FE': (-0.17453293, 1.5708),
    'middle_MCP_AA': (-0.3491, 0.3491),
    'middle_PIP': (0.0, 1.7453),
    'middle_DIP': (0.0, 1.3963),
    'ring_MCP_FE': (-0.17453293, 1.5708),
    'ring_MCP_AA': (-0.3491, 0.3491),
    'ring_PIP': (0.0, 1.7453),
    'ring_DIP': (0.0, 1.3963),
    'pinky_CMC': (0.0, 0.2618),
    'pinky_MCP_FE': (-0.17453293, 1.5708),
    'pinky_MCP_AA': (-0.3491, 0.3491),
    'pinky_PIP': (0.0, 1.7453),
    'pinky_DIP': (0.0, 1.3963),
}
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


def _h2(prof, dirs):
    """layout + per-dim hand ranges of the H2 profiles; joint names from the source dataset of every data dir"""
    lim, seen = {"state": {}, "action": {}}, set()
    for d in dirs:
        with open(os.path.join(str(d), "meta/hb_fastwam_interface.json")) as f:
            src = json.load(f)["source"]
        with open(os.path.join(src, "meta/info.json")) as f:
            feat = json.load(f)["features"]
        st, ha = feat["observation.state"]["names"], feat["action.hands"]["names"]
        assert len(st) == 75 and len(ha) == 44, (len(st), len(ha))
        seen.add((tuple(st), tuple(ha)))
    assert len(seen) == 1, "joint names differ between the data dirs"
    st, ha = seen.pop()
    for grp, names in (("state", st[31:]), ("action", ha)):
        for j, n in enumerate(names):
            side, joint = n.split("_", 1)
            assert side in ("left", "right"), n
            lim[grp][31 + j] = SHARPA_JOINT_LIMITS[joint]
    return dict(state_hands=range(31, 75), state_gravity=range(75, 78), action_hands=range(31, 75), sdim=78,
                adim=82 if prof == "h2p" else 75), lim


def apply(stats, dirs=()):
    prof = os.environ.get("HB_FW_PROFILE", "g1")
    if prof == "g1":
        L, lim = G1, None
    elif prof in ("h2", "h2p"):
        L, lim = _h2(prof, dirs)
    else:
        raise SystemExit(f"hb_fastwam_normv2: unknown profile {prof}")
    changes = {"rules": ("hands [0,1]" if lim is None else "hands Sharpa URDF limits") + "; hand/gravity span < 0.02 -> constant (state min=max=mean; action mean +- %g)" % ACT_HALF,
               "state": [], "action": []}
    for grp, hands, grav, dim in (("state", L["state_hands"], L["state_gravity"], L["sdim"]),
                                   ("action", L["action_hands"], (), L["adim"])):
        s = stats[grp]["default"]
        lo, kind, dt = _arr(s["global_min"])
        hi, _, _ = _arr(s["global_max"])
        mean, _, _ = _arr(s["global_mean"])
        assert lo.size == dim and hi.size == dim, (grp, lo.size, dim)
        for d in list(hands) + list(grav):
            span = hi[d] - lo[d]
            if span < SPAN:
                v = float(mean[d])
                # 2026-12-12: a command that moves a little (H2 Sharpa targets) keeps a half width of SPAN: the target stays
                # inside +-1 (ACT_HALF would scale it to the +-5 clamp) and the decoded value within 0.02 rad of the mean
                h = ACT_HALF if span < 1e-6 else SPAN
                new = (v, v) if grp == "state" else (v - h, v + h)
                why = "constant"
            elif d in hands:
                new, why = ((0.0, 1.0) if lim is None else lim[grp][d]), "hand physical range"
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
        st = apply(g0(self, *a, **k), list(self.dataset_dirs))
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
