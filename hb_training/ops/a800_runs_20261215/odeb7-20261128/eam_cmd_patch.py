"""2026-11-28 (owner 11-27: every new training learns the COMMANDED hands; FLASH / ODE history keeps the measured hands):
layout g1cmd in HumanWAM hb_training/eval-action-mse. Action (ground truth, stats) = motion_token64 | teleop inspire
L/R hand cmd; the cached `history` (the protocol's past_action) = motion_token64 | measured inspire L/R hands.
Same dims and groups as g1. Adds task b7gv3c (B7 green v3, three-factor stall trim, HF @81b2982b)."""
import shutil, sys
G = sys.argv[1]
D = G + '/eval-action-mse'
SUF = '.bak-g1cmd-20261128'


def edit(name, pairs):
    p = f'{D}/{name}'
    s = open(p).read()
    if 'g1cmd' in s:
        print('already', name); return
    shutil.copy2(p, p + SUF)
    for old, new in pairs:
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        s = s.replace(old, new)
    open(p, 'w').write(s); print('patched', name)


edit('hb_eval_common.py', [
    ('    "h2": dict(state_dim=78, action_dim=75,',
     '    # 2026-11-28 owner rule 11-27: action = motion_token64 | COMMANDED inspire L6 | R6; past_action history keeps the\n'
     '    # measured hands (cache array "history")\n'
     '    "g1cmd": dict(state_dim=44, action_dim=76, cams=("ego_view", "chest"),\n'
     '                  groups={"motion_token": (0, 64), "hands": (64, 76)}),\n'
     '    "h2": dict(state_dim=78, action_dim=75,'),
    ('    "a17cr4": (P / "a17-unscrew-bottle-cropped-v4-f710531/data", None, "h2"),',
     '    "a17cr4": (P / "a17-unscrew-bottle-cropped-v4-f710531/data", None, "h2"),\n'
     '    "b7gv3c": (P / "b7-green-clothes-hamper-v3-81b2982/data", None, "g1cmd"),  # 2026-11-28: B7 green v3 (three-factor '
     'stall trim, HF @81b2982b), commanded hands'),
    ('"past_action": action[max(0, t - HORIZON):t],',
     '"past_action": (z["history"] if "history" in z.files else action)[max(0, t - HORIZON):t],'),
])
edit('hb_inloop_core.py', [
    ('past_action=action[max(0, t - E.HORIZON):t].copy()',
     'past_action=(z["history"] if "history" in z.files else action)[max(0, t - E.HORIZON):t].copy()'),
])
s = open(f'{D}/build_cache.py').read()
if 'g1cmd' not in s:
    shutil.copy2(f'{D}/build_cache.py', f'{D}/build_cache.py' + SUF)
    old = '    if lay == "g1":\n'
    assert s.count(old) == 1
    s = s.replace(old, '    if lay in ("g1", "g1cmd"):\n')
    old = ('        return body, ["observation.state", "observation.inspire_left_hand_state", "observation.inspire_right_hand_state",\n'
           '                      "observation.projected_gravity", "action.motion_token", "task_index", "frame_index"]\n')
    assert s.count(old) == 1
    s = s.replace(old, '        cols = ["observation.state", "observation.inspire_left_hand_state", "observation.inspire_right_hand_state",\n'
                       '                "observation.projected_gravity", "action.motion_token", "task_index", "frame_index"]\n'
                       '        if lay == "g1cmd":  # 2026-11-28: the commanded hands are the action\n'
                       '            for k in ("teleop.inspire_left_hand_cmd", "teleop.inspire_right_hand_cmd"):\n'
                       '                assert f[k]["shape"] == [6], (task, k, f[k]["shape"])\n'
                       '            cols += ["teleop.inspire_left_hand_cmd", "teleop.inspire_right_hand_cmd"]\n'
                       '        return body, cols\n')
    old = '        action = np.concatenate([a["action.motion_token"], L, R], -1)\n'
    assert s.count(old) == 1
    s = s.replace(old, old + '        if "teleop.inspire_left_hand_cmd" in a:  # g1cmd: commanded hands as action, measured as history\n'
                             '            HISTORY[(task, ep)] = action.astype(np.float32)\n'
                             '            cl, cr = a["teleop.inspire_left_hand_cmd"], a["teleop.inspire_right_hand_cmd"]\n'
                             '            assert cl.min() >= 0 and cl.max() <= 1 and cr.min() >= 0 and cr.max() <= 1, (task, ep)\n'
                             '            action = np.concatenate([a["action.motion_token"], cl, cr], -1)\n')
    old = 'def read_numeric(task, ep):\n'
    assert s.count(old) == 1
    s = s.replace(old, 'HISTORY = {}  # g1cmd: (task, ep) -> motion_token | measured hands (the cached past_action)\n\n\n' + old)
    lines = s.split('\n')
    i = next(k for k, l in enumerate(lines) if 'arrs = {"state": state, "action": action' in l)
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines.insert(i + 1, ind + 'if (task, ep) in HISTORY:\n' + ind + '    arrs["history"] = HISTORY.pop((task, ep))')
    s = '\n'.join(lines)
    open(f'{D}/build_cache.py', 'w').write(s); print('patched build_cache.py')
print('EAM_PATCH_OK')
