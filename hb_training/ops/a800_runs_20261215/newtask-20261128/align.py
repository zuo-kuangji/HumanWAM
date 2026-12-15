import json, sys
# A15 / A19 against A17 cropped-v4: same H2 + Sharpa schema (episode counts differ: 150 vs 100)
a = json.load(open(sys.argv[1] + '/meta/info.json')); b = json.load(open(sys.argv[2] + '/meta/info.json'))
print(sys.argv[3], 'new', a['total_episodes'], a['total_frames'], a['fps'], a.get('robot_type'), '| ref', b['total_episodes'], b['total_frames'], b['fps'])
fa = {k: v.get('shape') for k, v in a['features'].items()}; fb = {k: v.get('shape') for k, v in b['features'].items()}
diff = {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
print('feature/shape diff vs ref:', diff)
try: print('modality.json', 'identical' if open(sys.argv[1] + '/meta/modality.json').read() == open(sys.argv[2] + '/meta/modality.json').read() else 'DIFFERS')
except Exception as e: print('modality.json', e)
# 2026-11-28: observation.task_state ([3] in A15 vs [4] in A17) is read by no model, contract or eval code
bad = [k for k in diff if not k.startswith(('observation.images.', 'annotation.')) and k != 'observation.task_state']
assert a['fps'] == 30 and not bad, bad
assert fa['observation.state'] == [75] and fa['action.body_target'] == [31] and fa['action.hands'] == [44], 'H2 interface'
for c in ('observation.images.head', 'observation.images.chest'): assert c in fa, c
print('ALIGN_OK (velocity fields excluded by the h2_sharpa contract, as A17 / A18)')
