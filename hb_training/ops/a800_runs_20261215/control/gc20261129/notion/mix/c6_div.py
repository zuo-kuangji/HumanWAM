# 2026-12-13 hb训练部署: divergence check for the segmented GR00T C6 v2 retrain (groot_c6v2_03.sh).
# c6_div.py check <jsonl> <ck,ck,...>            -> prints the checkpoint to go back to, or nothing when the run is healthy
# c6_div.py trim <jsonl> <step>                  -> moves the evaluations after <step> to <jsonl>.rolled-back
# Diverged = the last evaluation at or before the newest checkpoint is > 3 x the lowest one so far (the 12-06 run went 0.034 -> 3.26).
import json, os, sys
def rows(p):
    out = []
    if os.path.isfile(p):
        for l in open(p):
            try: r = json.loads(l); out.append((int(r['step']), float(r['nmse']), l))
            except Exception: pass
    return out
mode, p, a = sys.argv[1:4]
if mode == 'check':
    cks = sorted(int(x) for x in a.split(',') if x)
    ev = {s: n for s, n, _ in rows(p)}
    ev = {s: n for s, n in ev.items() if cks and s <= cks[-1]}
    if ev:
        bad = lambda n: not n <= 3 * min(ev.values())   # also true for nan
        if bad(ev[max(ev)]):
            t_min = min(ev, key=ev.get)
            good = [c for c in cks if any(s <= c for s in ev) and not bad(ev[max(s for s in ev if s <= c)])]
            print(good[-1] if good else 0)
else:
    t = int(a); r = rows(p)
    with open(p + '.rolled-back', 'a') as f: f.writelines(l for s, _, l in r if s > t)
    with open(p + '.tmp', 'w') as f: f.writelines(l for s, _, l in r if s <= t)
    os.replace(p + '.tmp', p)
