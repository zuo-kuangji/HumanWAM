import json, sys
d = [json.loads(l.split(' ', 1)[1]) for l in open(sys.argv[1]) if l.startswith('CPU_VERIFY')][0]
vid = sorted(d.get('video', []))
ok = d['episodes'] == 100 and d['state_total'] == 78 and d['action_total'] == 75 and len(vid) == 2 \
    and any('head' in v for v in vid) and any('chest' in v for v in vid)
print('GROOT_CHECK', ok, d['episodes'], d['state_total'], d['action_total'], vid,
      {k: v for k, v in d.items() if k not in ('columns', 'video')})
sys.exit(0 if ok else 1)
