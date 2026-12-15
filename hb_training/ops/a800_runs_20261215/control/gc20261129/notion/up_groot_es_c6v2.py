"""2026-12-10 hb训练部署 (early-stopped variant): GR00T new 3-factor-trimmed tasks (user 12-09) -> public HF humanoid-benchmark/groot
<task_dir>/b512-cmd/step-NNNNNN. Same rule as up_groot_notion.py: best (lowest in-training nMSE after half) + last;
weights + eval/deploy metadata + in-loop records, no optimizer / scheduler / rng. Refuses an existing target path.
Usage (master-0): $G/envs/psi0/bin/python up_groot_new9.py <a12c|a4c|a28c> [--dry]"""
import hashlib, json, os, re, shutil, socket, sys, time
from pathlib import Path

_o = socket.getaddrinfo
def _gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else (h or '')
    ok = hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))
    return _o('10.93.0.90', *a, **k) if ok else _o(h, *a, **k)
socket.getaddrinfo = _gw
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'

G = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109')
REPO = 'humanoid-benchmark/groot'
SUB = 'b512-v2-cmd'
# key: (HF task dir = dataset repo name, dataset @ revision, episodes, total frames, steps)
JOBS = {'c6v2': ('c6-bathroom-door-fetch', 'humanoid-benchmark/c6-bathroom-door-fetch-expert-v1@4d1182b2', 100, 206853, 77000), 'a12c': ('a12-parcel-through-bedroom-door', 'humanoid-benchmark/a12-parcel-through-bedroom-door@9b5c20c9', 100, 34476, 13000),
        'a4c': ('a4-garment-off-rack-expert-v1', 'humanoid-benchmark/a4-garment-off-rack-expert-v1@a9fc974d', 100, 38567, 15000),
        'a28c': ('a28-cabinet-to-window-table-30hz', 'humanoid-benchmark/a28-cabinet-to-window-table-30hz@9fd6b15e', 100, 66255, 25000),
        'a19t': ('a19-screw-bottle', 'humanoid-benchmark/a19-screw-bottle@99d7abe0', 149, 223050, 56000)}
HANDS = {'a19t': 'H2 Sharpa hands, HumanWAM h2 profile (2 cameras head+chest)'}
SKIP = re.compile(r'(optimizer|scheduler|rng_state|^global_step|^latest$|zero_to_fp32|training_args\.bin|trainer_state\.json)')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def link_tree(src, dst):
    for p in src.rglob('*'):
        rel = p.relative_to(src)
        if any(SKIP.search(part) for part in rel.parts):
            continue
        q = dst / rel
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif not q.exists():
            q.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, q)


def main():
    task = sys.argv[1]; dry = '--dry' in sys.argv
    tdir, data, eps, frames, steps = JOBS[task]
    run = G / 'groot-runs-2x32' / 'c6v2.es25250-20261213'; prod = run / 'production'
    es = json.loads((run / 'early_stop.json').read_text())
    assert not (run / 'production-complete.json').is_file(), task
    cks = sorted(int(d.name.split('-')[1]) for d in prod.glob('checkpoint-*') if (d / 'model.safetensors.index.json').is_file())
    last = cks[-1]
    keep = [c for c in es['checkpoints'] if c['step'] == last]
    assert keep and es['stopped_at_step'] >= last, (task, cks, es.get('checkpoints'))
    best = {'step': last, 'nmse': keep[0]['nmse'], 'note': 'kept checkpoint at early stop'}
    st = G / 'hf-staging' / f'groot-{task}-{SUB}'
    if st.exists():
        shutil.rmtree(st)
    picks = {last: (f"early stop at step {es['stopped_at_step']} (patience 6, warm-up excluded); lowest in-training nMSE was "
                    f"step {es['best_eval']['step']} ({es['best_eval']['nmse']:.5f}) but it was before half of the planned steps, so no best "
                    f"copy was kept and its checkpoint was pruned; this is the newest kept checkpoint (nMSE {best['nmse']:.5f})")}
    for s, why in sorted(picks.items()):
        d = st / f'step-{s:06d}'
        d.mkdir(parents=True)
        if (prod / f'checkpoint-{s}').is_dir():
            link_tree(prod / f'checkpoint-{s}', d)
        if s == best['step'] and s != last:
            link_tree(prod / 'best', d)
        for f in ('model.safetensors.index.json', 'config.json'):
            assert (d / f).is_file(), (d, f)
        proto = dict(model='GR00T N1.7 (full fine-tune)', task_key=task, task_dir=tdir, dataset=data, episodes=eps,
                     mean_frames_per_episode=round(frames / eps, 2), hands=HANDS.get(task, 'commanded (teleop.inspire_*_hand_cmd), rule 2026-11-27'),
                     stall_trim='3-factor (meta/stall_trim_3factor.json)', global_step=s, run_step=s, total_steps=steps, planned_steps=steps,
                     steps_rule='ceil to 1000 of 20000 x mean frames / 544.33 (user 2026-11-28/29)',
                     seed=42, layout='2 nodes x 8 GPUs x 32 = 512, no gradient accumulation, lr 1e-4, warm-up 5 %, cosine',
                     augmentation='v2 (hb_aug_v2)', selection=why,
                     in_training_nmse=best, in_training_nmse_best_overall=es['best_eval'],
                     checkpoint_rule='user 2026-11-30: ~60 % / ~80 % + last, best after half; early-stopped before the first release point, released here: the kept checkpoint',
                     training_note='trained in resumed segments (--resume_from_checkpoint: weights, optimizer, scheduler, RNG) '
                                   'to keep host RAM bounded; recipe, layout, steps and seed unchanged',
                     early_stop={k: es[k] for k in ('rule', 'patience', 'warmup_steps_excluded', 'stopped_at_step', 'best_eval', 'last') if k in es}, code='HumanWAM main hb_training/hb_groot (A800)',
                     uploaded=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        (d / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
        sums = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}
        (d / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    logs = st / 'training_records'; logs.mkdir()
    for p in list((run / 'logs').glob('*inloop*')) + list(prod.glob('*inloop*')) + [run / 'early_stop.json', run / 'logs' / 'best-saves.jsonl']:
        if p.is_file() and not (logs / p.name).exists():
            os.link(p, logs / p.name)
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    print('STAGED', st, len(local), 'files', sum(local.values()) // 2**20, 'MiB', sorted(picks), flush=True)
    if dry:
        return
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    api = HfApi(token=Path('/root/.hb-secrets/hf_token').read_text().strip())
    path = f'{tdir}/{SUB}'
    try:
        exists = any(True for _ in api.list_repo_tree(REPO, path_in_repo=path))
    except EntryNotFoundError:
        exists = False
    if exists:
        raise SystemExit(f'{path} already exists on HF -> stop')
    ci = api.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=path,
                           commit_message=f'GR00T {task} (3-factor trim, early stop at {es["stopped_at_step"]}/{steps}): kept step-{last:06d}')
    commit = getattr(ci, 'oid', None) or str(ci)
    remote = {e.path[len(path) + 1:]: e.size for e in api.list_repo_tree(REPO, path_in_repo=path, recursive=True)
              if getattr(e, 'size', None) is not None and not getattr(e, 'tree_id', None)}
    bad = sorted(k for k in local if remote.get(k) != local[k])
    res = dict(repo=REPO, path=path, commit=commit, steps=sorted(picks), best=best, files=len(local), size_mismatch_or_missing=bad,
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (G / 'control' / 'gc20261129' / 'notion' / f'upload-groot-{task}.json').write_text(json.dumps(res, indent=1) + '\n')
    print('RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
