import json, math, os, shutil, time
from pathlib import Path
G = Path(os.environ['G']); M = G / 'control/gc20261129/notion/mix'; ES = G / 'control/earlystop/runs.json'
rows = [l.split() for l in (M / 'fastwam_new12.tab').read_text().splitlines() if l.strip() and l[0] != '#']
for t, st, prof, port, sv in rows:
    I = json.loads((G / 'fastwam/data' / t / 'meta/hb_fastwam_interface.json').read_text())
    mean = I['frames'] / I['episodes']; want = math.ceil(40000 * mean / 544.33 / 1000) * 1000
    s = int(st); w = [round(.6 * s / 1000) * 1000, round(.8 * s / 1000) * 1000, s]
    assert want == s and w == [int(x) for x in sv.split(',')], (t, want, s, w, sv)
    print(t, 'episodes', I['episodes'], 'mean', round(mean, 2), 'steps', s, 'saves', w, 'OK')
runs = json.loads(ES.read_text()); names = {r['name'] for r in runs}
keys = set(runs[-1])
for t, st, prof, port, sv in rows:
    n = f'fastwam-{t}-nv2'; root = G / 'fastwam/runs' / f'{t}-nv2-s{st}'
    if n in names: continue
    runs.append(dict(name=n, model='FastWAM', root=str(root), jsonl='out/inloop-mse.jsonl', ckpt_glob='out/checkpoints/state/step_*',
                     ckpt_step_re='step_(\\d+)$', done_markers=['complete.json'], write_markers=[], patience=6, warmup_steps=int(int(st) * .05),
                     best_dir='best', kill_regex='hb_fastwam_train\\.py.*' + str(root) + '/out'))
assert keys <= set(runs[-1]) | {'best_dir'}, keys
shutil.copy2(ES, str(ES) + '.bak-fw12-20261212')
tmp = ES.with_suffix('.json.tmp-fw12'); tmp.write_text(json.dumps(runs, indent=1)); json.loads(tmp.read_text()); os.replace(tmp, ES)
print('runs.json', len(names), '->', len(runs)); print(json.dumps(runs[-1], indent=1)[:900])
