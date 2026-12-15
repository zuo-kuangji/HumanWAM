"""Interface checks for the newest pause-trim big-model data views (2026-11-27).
groot   <verify log> <episodes> <g1|h2|h2p>      state / action / camera dims of the GR00T view
fastwam <data dir> <reference data dir> <episodes>  FastWAM interface equal to the previous version of the task
"""
import json
import sys

mode = sys.argv[1]
if mode == 'groot':
    log, n, prof = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    d = [json.loads(l.split(' ', 1)[1]) for l in open(log) if l.startswith('CPU_VERIFY')][0]
    want = {'g1': (44, 76, ['video.chest', 'video.ego_view']),
            'h2': (78, 75, ['video.chest', 'video.head']),
            'h2p': (78, 82, ['video.chest', 'video.head'])}[prof]
    ok = (d['episodes'] == n and d['state_total'] == want[0] and d['action_total'] == want[1]
          and sorted(d['video']) == want[2] and d['patched'] and d['proprio_max_abs_deg'] <= 2.75)
    print('GROOT_CHECK', ok, d['episodes'], d['state_total'], d['action_total'], sorted(d['video']), d['proprio_max_abs_deg'])
else:
    new, ref, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
    d = json.load(open(new + '/meta/hb_fastwam_interface.json'))
    r = json.load(open(ref + '/meta/hb_fastwam_interface.json'))
    info = json.load(open(new + '/meta/info.json'))
    ok = (d['profile'] == r['profile'] and d['state_dim'] == r['state_dim'] and d['action_dim'] == r['action_dim']
          and d['cameras'] == r['cameras'] and int(d['episodes']) == n
          and not any('vel' in k for k in info['features'] if k.startswith('observation.state')))
    print('FASTWAM_CHECK', ok, {k: d.get(k) for k in ('profile', 'state_dim', 'action_dim', 'cameras', 'episodes', 'frames')},
          'ref', {k: r.get(k) for k in ('profile', 'state_dim', 'action_dim', 'cameras')})
sys.exit(0 if ok else 1)
