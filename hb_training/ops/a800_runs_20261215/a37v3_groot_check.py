import json, sys
d = [json.loads(l.split(' ', 1)[1]) for l in open(sys.argv[1]) if l.startswith('CPU_VERIFY')][0]
ok = (d['episodes'] == int(sys.argv[2]) and d['state_total'] == 44 and d['action_total'] == 76 and d['patched']
      and d['proprio_max_abs_deg'] <= 2.75)
print('GROOT_CHECK', ok, d['episodes'], d['state_total'], d['action_total'], sorted(d['video']), d['proprio_max_abs_deg'])
sys.exit(0 if ok else 1)
