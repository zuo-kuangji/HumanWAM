import json, os, sys
# 2026-11-29: tail data A15 v3 (H2, vs A17 cropped-v4) and C6 v2 (G1, vs the old C6 @3afba69; commanded hands). Both must carry
# the 3-factor stall trim record (user 2026-11-29: every task is trained only on 3-factor trimmed data).
new, ref, key, prof = sys.argv[1:5]
a = json.load(open(new + '/meta/info.json')); b = json.load(open(ref + '/meta/info.json'))
print(key, prof, 'new', a['total_episodes'], a['total_frames'], a['fps'], a.get('robot_type'), '| ref', b['total_episodes'], b['total_frames'], b['fps'])
assert os.path.isfile(new + '/meta/stall_trim_3factor.json'), 'no meta/stall_trim_3factor.json'
print('stall_trim_3factor.json', os.path.getsize(new + '/meta/stall_trim_3factor.json'), 'bytes')
fa = {k: v.get('shape') for k, v in a['features'].items()}; fb = {k: v.get('shape') for k, v in b['features'].items()}
diff = {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
print('feature/shape diff vs ref:', diff)
# task_state differs between tasks (A15 3, A17 4) and is not a model input
bad = [k for k in diff if not k.startswith(('observation.images.', 'annotation.', 'observation.task_state'))]
assert a['fps'] == 30 and not bad, bad
if prof == 'h2':
    assert fa['observation.state'] == [75] and fa['action.body_target'] == [31] and fa['action.hands'] == [44], 'H2 interface'
    cams = ('observation.images.head', 'observation.images.chest')
else:
    assert fa['action.motion_token'] == [64] and fa['observation.inspire_left_hand_state'] == [6], 'G1 interface'
    for k in ('teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd'):
        assert fa.get(k) == [6], ('commanded hands', k, fa.get(k))
    cams = ('observation.images.ego_view', 'observation.images.chest')
for c in cams:
    assert c in fa, c
print('ALIGN_OK', key, prof, a['total_episodes'], 'episodes', round(a['total_frames'] / a['total_episodes'], 2), 'frames per episode')
