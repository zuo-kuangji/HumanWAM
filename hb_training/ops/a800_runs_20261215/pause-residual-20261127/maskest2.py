"""Same estimate with the project's own idle velocity limits (H2 cropped-v4 idle trim, modelled on openpi):
action and state still below 0.03 rad/s, pelvis below 0.02 m/s, i.e. per 30 Hz step 0.001 rad and 0.00067 m.
G1: state joints (29) + measured fingers (12, fraction, same 0.001 per step) + root position; H2: body/hand targets and
state joints (75) + locomotion command zero. Static step = every signal below its per-step limit. Read only."""
import json, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, sys.argv[4]); from maskest import openpi_keep


def arr(t, k):
    return np.asarray(t[k].to_pylist(), dtype=np.float64)


def main(root, name, robot, _):
    info = json.load(open(f'{root}/meta/info.json')); H = [16, 32] if robot == 'h2' else [16]
    tot = st = op = 0; ch = {h: 0 for h in H}; runs = []
    for ep in range(info['total_episodes']):
        cols = (['observation.state', 'observation.root_position', 'observation.inspire_left_hand_state', 'observation.inspire_right_hand_state', 'action.motion_token']
                if robot == 'g1' else ['observation.state', 'action.body_target', 'action.hands', 'action.locomotion'])
        t = pq.read_table(f'{root}/' + info['data_path'].format(episode_chunk=ep // info['chunks_size'], episode_index=ep), columns=cols)
        if robot == 'g1':
            parts = [(arr(t, 'observation.state')[:, :29], 0.001), (np.hstack([arr(t, 'observation.inspire_left_hand_state'), arr(t, 'observation.inspire_right_hand_state')]), 0.001),
                     (arr(t, 'observation.root_position'), 0.02 / 30)]
            walk = np.zeros(len(t), bool)
        else:
            parts = [(arr(t, 'observation.state'), 0.001), (arr(t, 'action.body_target'), 0.001), (arr(t, 'action.hands'), 0.001)]
            walk = np.abs(arr(t, 'action.locomotion')).max(1) > 1e-6
        n = len(t); static = np.ones(n, bool)
        for a, lim in parts:
            static &= np.r_[np.abs(np.diff(a, axis=0)).max(1) < lim, True]
        static &= ~walk
        tot += n; st += int(static[:-1].sum())
        k = openpi_keep(static); op += int((~k).sum())
        for h in H:
            frac = np.convolve(np.r_[static, np.ones(h, bool)].astype(float), np.ones(h), 'valid')[:n] / h
            ch[h] += int((frac >= 0.5).sum())
        i = 0
        while i < n - 1:
            if static[i]:
                j = i
                while j < n - 1 and static[j]: j += 1
                runs.append(j - i); i = j
            else: i += 1
    r = np.array(runs) if runs else np.zeros(1)
    print(json.dumps(dict(dataset=name, rule='idle velocity 0.03 rad/s, 0.02 m/s', frames=tot, static_steps_pct=round(100 * st / tot, 1),
                          static_runs_ge7=int((r >= 7).sum()), longest_static_run=int(r.max()),
                          openpi_excluded_pct=round(100 * op / tot, 1),
                          **{f'chunk{h}_half_static_excluded_pct': round(100 * c / tot, 1) for h, c in ch.items()})))


if __name__ == '__main__':
    main(*sys.argv[1:5])
