"""Early stop on the in-training MSE (user 2026-11-29: 「每 250 步看一次，连续3次 MSE都没有下降的话，就停，保留MSE 最低的存档」).
Daemon on master-0 (setsid nohup python3 es_watch.py &). Every 5 min, for every run in runs.json that is training:
  series = <run>/logs/inloop-mse.jsonl (step, nmse), one evaluation every 250 steps;
  trigger when there are >= 4 evaluations and the last 3 are all >= the minimum of the evaluations before them,
  and at least one checkpoint of this run exists (otherwise wait: stopping would leave nothing to keep).
On a trigger: the run is stopped on every node through the nodectl kill request (control/kill-<id>.req, first line = a
regex of the training command line), a done marker keeps it from being resumed, and <run>/early_stop.json records the
rule, the step, the curve, every checkpoint with the nMSE of its evaluation (or the nearest one, marked) and the
checkpoint kept (lowest nMSE). Nothing is deleted. runs.json is re-read every loop, so runs can be added while it runs."""
import json, os, re, sys, time
from pathlib import Path
G = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109')
D = G / 'control' / 'earlystop'
RULE = ('every 250 steps; stop when the last <patience> evaluations after the warm-up are all >= the minimum of the earlier '
        'post-warm-up ones (user 2026-11-29; HumanWAM main 1036efd: every model 6 in a row, warm-up evaluations excluded)')


def log(*a):
    with open(D / 'es.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%dT%H:%M:%SZ ', time.gmtime()) + ' '.join(str(x) for x in a) + '\n')


def series(p):
    out = {}
    if p.is_file():
        for line in p.read_text(errors='replace').splitlines():
            try:
                r = json.loads(line)
                out[int(r['step'])] = float(r['nmse'])
            except Exception:
                pass
    return sorted(out.items())


def checkpoints(r):
    pat, rx = r['ckpt_glob'], re.compile(r['ckpt_step_re'])
    res = []
    for c in Path(r['root']).glob(pat):
        m = rx.search(c.name)
        if m and c.is_dir():
            res.append((int(m.group(1)), c))
    return sorted(res)


def check(r, st):
    name, root = r['name'], Path(r['root'])
    if (D / f'{name}.stopped').exists() or any((root / m).exists() for m in r['done_markers']):
        return
    js = sorted(root.glob(r['jsonl']))  # a glob: Psi-Zero writes it into its timestamped project dir
    if not js:
        return
    s_all = series(js[0])
    # 2026-11-29 rule per model (HumanWAM main 36b7b24): raw-weight models (GR00T, Psi-Zero) skip the warm-up evaluations and
    # need 6 in a row without a new minimum; EMA models 3 in a row (r['patience'], r['warmup_steps'])
    k, wu = int(r.get('patience', 3)), int(r.get('warmup_steps', 0))
    s = [x for x in s_all if x[0] > wu]
    if len(s) < k + 1:
        return
    steps, vals = [x[0] for x in s], [x[1] for x in s]
    best_before = min(vals[:-k])
    last3 = vals[-k:]
    if not all(v >= best_before for v in last3):
        return
    cks = checkpoints(r)
    if not cks:
        if st.get(name) != 'waiting':
            log(name, 'rule met at step', steps[-1], 'but no checkpoint yet: waiting')
            st[name] = 'waiting'
        return
    ev = dict(s_all)
    steps_all = [x[0] for x in s_all]
    rows = []
    for cs, c in cks:
        if cs in ev:
            rows.append(dict(step=cs, path=str(c), nmse=ev[cs], eval_step=cs))
        else:
            near = min(steps_all, key=lambda t: abs(t - cs))
            rows.append(dict(step=cs, path=str(c), nmse=ev[near], eval_step=near, approx=True))
    keep = min(rows, key=lambda x: x['nmse'])
    bd = r.get('best_dir')  # 2026-11-30 user: the early stop keeps / evaluates / uploads the best save (after half)
    if bd and (root / bd / 'hb_best.json').is_file():
        bj = json.loads((root / bd / 'hb_best.json').read_text())
        keep = dict(step=int(bj['step']), path=str(root / bd), nmse=float(bj['nmse']), eval_step=int(bj['step']), best=True)
    best_i = vals.index(min(vals))
    # hb_nodectl.sh executes only control/kill-*.req (fixed 2026-11-29: the first version wrote es-*.req, never executed)
    rid = f"kill-es-{name}-{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}"
    (G / 'control' / f'{rid}.req').write_text(r['kill_regex'] + '\n')
    for m in r.get('write_markers', []):
        (root / m).write_text(f'early stop {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} (es_watch {rid})\n')
    rec = dict(rule=RULE, patience=k, warmup_steps_excluded=wu, run=name, model=r['model'], stopped_at_step=steps[-1],
               best_eval=dict(step=steps[best_i], nmse=vals[best_i]), best_before_last=best_before, last=dict(zip(steps[-k:], last3)),
               checkpoints=rows, kept=keep, kill_request=rid, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               curve=[dict(step=a, nmse=b) for a, b in s_all])
    (root / 'early_stop.json').write_text(json.dumps(rec, indent=1))
    (D / f'{name}.stopped').write_text(json.dumps(rec, indent=1))
    log(name, 'EARLY STOP at step', steps[-1], 'best', steps[best_i], vals[best_i], 'keep', keep['step'], keep['nmse'], 'kill', rid)


def main():
    D.mkdir(parents=True, exist_ok=True)
    log('es_watch start pid', os.getpid())
    st = {}
    while not (D / 'STOP').exists():
        try:
            runs = json.loads((D / 'runs.json').read_text())
        except Exception as e:
            log('runs.json unreadable', repr(e)); runs = []
        for r in runs:
            try:
                check(r, st)
            except Exception as e:
                log(r.get('name'), 'error', repr(e)[:300])
        time.sleep(300)
    log('es_watch stop')


if __name__ == '__main__':
    main()
