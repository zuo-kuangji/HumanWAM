"""Post-trim residual pause count for the G1 pause-trimmed datasets (A3 v4, A7 v4, B1 v2), 2026-11-27.

A hold = consecutive frames whose per-signal range (max - min over the window) stays within the limit for every
signal, found greedily from the left like a29_trim_stationary.retained_frames. Two levels, both from the published
A29 rule (meta/expert_trim.json of a29-drawer-close-expert-v1, quoted in the H2 trim.json):
  pause      body 0.12 rad, fingers 0.02, pelvis 2 cm, wrists 2 cm      (what qualifies as a hold for trimming)
  standstill body 0.03 rad, fingers 0.008, pelvis 5 mm, wrists 4 mm     (the A29 body_hold_limits)
Reports holds of more than 3 frames (>= 4) on the published training rows. Read only.
"""
import json, sys
from collections import Counter
import numpy as np, pyarrow.parquet as pq

LEVELS = {'pause': dict(body=0.12, fingers=0.02, pelvis=0.02, wrists=0.02),
          'standstill': dict(body=0.03, fingers=0.008, pelvis=0.005, wrists=0.004)}
BINS = [(4, 4), (5, 6), (7, 9), (10, 15), (16, 29), (30, 10**9)]


def arr(t, k):
    return np.asarray(t[k].to_pylist(), dtype=np.float64)


def holds(x, minimum=4):
    out, i, n = [], 0, len(x)
    while i < n:
        lo = hi = x[i]; e = i + 1
        while e < n:
            lo = np.minimum(lo, x[e]); hi = np.maximum(hi, x[e])
            if (hi - lo).max() > 1.: break
            e += 1
        if e - i >= minimum: out.append((i, e)); i = e
        else: i += 1
    return out


def main(root, name):
    info = json.load(open(f'{root}/meta/info.json'))
    res = {lv: dict(runs=[], episodes_with=0) for lv in LEVELS}
    total = 0
    for ep in range(info['total_episodes']):
        t = pq.read_table(f'{root}/' + info['data_path'].format(episode_chunk=ep // info['chunks_size'], episode_index=ep))
        st = arr(t, 'observation.state'); eef = arr(t, 'observation.eef_state')
        sig = dict(body=st[:, :29], fingers=np.hstack([arr(t, 'observation.inspire_left_hand_state'), arr(t, 'observation.inspire_right_hand_state')]),
                   pelvis=arr(t, 'observation.root_position'), wrists=eef[:, [0, 1, 2, 7, 8, 9]])
        n = len(st); total += n
        fingers = sig['fingers']
        for lv, lim in LEVELS.items():
            x = np.hstack([sig[k] / lim[k] for k in lim])
            hs = holds(x)
            if hs: res[lv]['episodes_with'] += 1
            for a, b in hs:
                nxt = fingers[b:b + 9]
                hand_next = bool(len(nxt) > 1 and (nxt.max(0) - nxt.min(0)).max() > 0.02)
                where = 'start' if a < 0.05 * n else 'end' if b > 0.95 * n else 'middle'
                res[lv]['runs'].append(dict(ep=ep, a=a, b=b, len=b - a, hand_within_0p3s_after=hand_next, where=where))
    out = dict(dataset=name, episodes=info['total_episodes'], frames=total)
    for lv, r in res.items():
        runs = r['runs']; L = [x['len'] for x in runs]
        out[lv] = dict(holds_over_3=len(runs), episodes_with=r['episodes_with'], frames_in_holds=int(sum(L)),
                       frames_beyond_3=int(sum(l - 3 for l in L)), longest=max(L, default=0),
                       by_length={f'{a}-{b}' if b < 10**9 else f'{a}+': sum(a <= l <= b for l in L) for a, b in BINS},
                       by_position=dict(Counter(x['where'] for x in runs)),
                       followed_by_hand_motion_within_0p3s=sum(x['hand_within_0p3s_after'] for x in runs),
                       longest_examples=sorted(runs, key=lambda x: -x['len'])[:8])
    print(json.dumps(out))


if __name__ == '__main__':
    main(*sys.argv[1:3])
