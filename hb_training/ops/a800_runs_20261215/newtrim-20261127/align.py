import json, sys
a = json.load(open(sys.argv[1] + '/meta/info.json')); b = json.load(open(sys.argv[2] + '/meta/info.json'))
print(sys.argv[3], 'new', a['total_episodes'], a['total_frames'], a['fps'], '| old', b['total_episodes'], b['total_frames'], b['fps'])
fa = {k: v.get('shape') for k, v in a['features'].items()}; fb = {k: v.get('shape') for k, v in b['features'].items()}
diff = {k: (fa.get(k), fb.get(k)) for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
print('feature/shape diff vs old:', diff)
cams = lambda f: sorted(k for k in f if k.startswith('observation.images.'))
print('cameras new', cams(fa), 'old', cams(fb))
try: print('modality.json', 'identical' if open(sys.argv[1] + '/meta/modality.json').read() == open(sys.argv[2] + '/meta/modality.json').read() else 'DIFFERS')
except Exception as e: print('modality.json', e)
bad = [k for k in diff if not k.startswith('observation.images.')]
assert a['fps'] == b['fps'] == 30 and a['total_episodes'] == b['total_episodes'] and not bad, bad
assert not any('vel' in k for k in fa), 'velocity feature'
print('ALIGN_OK')
