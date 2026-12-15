"""Estimate how many training start indices an openpi-style idle mask would exclude (2026-11-27, read only).

A step t is static when the action barely changes from t to t+1 (every dim below its limit). Limits: the published seam
limits (G1 SONIC token 0.125 and measured fingers 0.005; H2 body target 0.17 rad and hand target 0.002), and a strict
variant at half of them. H2 locomotion/planner commands that are non-zero or change count as motion.
Two masks on the published (already trimmed) rows:
  openpi  exact DROID rule: static runs >= 7 removed, moving ranges < 16 removed, last 10 of each range removed
  chunk   a start t is removed when >= half of the H actions t..t+H-1 are static (end padded with the last action)
"""
import json, sys
import numpy as np, pyarrow.parquet as pq


def arr(t, k):
    return np.asarray(t[k].to_pylist(), dtype=np.float64)


def openpi_keep(static):
    n = len(static); keep = ~static.copy()
    i = 0
    while i < n:
        if static[i]:
            j = i
            while j < n and static[j]: j += 1
            if j - i < 7: keep[i:j] = True
            i = j
        else: i += 1
    out = np.zeros(n, bool); i = 0
    while i < n:
        if keep[i]:
            j = i
            while j < n and keep[j]: j += 1
            if j - i >= 16: out[i:max(i, j - 10)] = True
            i = j
        else: i += 1
    return out


def main(root, name, robot):
    info = json.load(open(f'{root}/meta/info.json')); H = [16, 32] if robot == 'h2' else [16]
    res = {}
    for scale in (1.0, 0.5):
        tot = 0; st = 0; op = 0; ch = {h: 0 for h in H}; eps_all = 0
        for ep in range(info['total_episodes']):
            t = pq.read_table(f'{root}/' + info['data_path'].format(episode_chunk=ep // info['chunks_size'], episode_index=ep))
            if robot == 'g1':
                parts = [(arr(t, 'action.motion_token'), 0.125), (np.hstack([arr(t, 'observation.inspire_left_hand_state'), arr(t, 'observation.inspire_right_hand_state')]), 0.005)]
                walk = np.zeros(len(t), bool)
            else:
                parts = [(arr(t, 'action.body_target'), 0.17), (arr(t, 'action.hands'), 0.002)]
                loco = arr(t, 'action.locomotion'); walk = np.abs(loco).max(1) > 1e-3
                if 'action.planner' in t.column_names:
                    pl = arr(t, 'action.planner'); walk |= np.r_[np.abs(np.diff(pl, axis=0)).max(1) > 1e-6, False]
            n = len(t)
            static = np.ones(n, bool)  # step t: change from t to t+1; last step static (padding)
            for a, lim in parts:
                d = np.abs(np.diff(a, axis=0)).max(1) < lim * scale
                static &= np.r_[d, True]
            static &= ~walk
            tot += n; st += int(static.sum())
            k = openpi_keep(static); op += int((~k).sum())
            for h in H:
                pad = np.r_[static, np.ones(h, bool)]
                frac = np.convolve(pad.astype(float), np.ones(h), 'valid')[:n] / h
                ch[h] += int((frac >= 0.5).sum())
            if not k.any(): eps_all += 1
        res[f'limits_x{scale}'] = dict(frames=tot, static_steps_pct=round(100 * st / tot, 1),
                                       openpi_excluded_pct=round(100 * op / tot, 1), episodes_fully_excluded_openpi=eps_all,
                                       **{f'chunk{h}_half_static_excluded_pct': round(100 * c / tot, 1) for h, c in ch.items()})
    print(json.dumps(dict(dataset=name, **res)))


if __name__ == '__main__':
    main(*sys.argv[1:4])
