"""2026-12-06 GR00T uploads for EARLY-STOPPED mix runs -> public HF humanoid-benchmark/groot <task_dir>/<sub>/step-NNNNNN.
Companion of up_groot_notion.py (which asserts the run reached its last step). Here es_watch stopped the run
(<run>/early_stop.json): ship the best (lowest in-training nMSE after half, production/best = the checkpoint the early stop
keeps) and the last full checkpoint written before the stop. Weights + eval/deploy metadata + training records only,
no optimizer / scheduler / rng. protocol.json per step with global_step / run_step. Refuses an existing target path.
Usage (master-0): <psi0 python> -I up_groot_es.py <task> [--dry]"""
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
# key: (task_dir, sub, dataset, episodes, mean frames, planned steps, hands/action, cameras)
JOBS = {'a15v3': ('a15-hitting-nail-v3', 'b512-v3', 'humanoid-benchmark/a15-hitting-nail@139187e6 (v3, 3-factor stall trim)',
                  150, 575.11, 22000, 'H2 commanded targets: body_target 31 + Sharpa hand targets 44 (h2_body31_hand44_h16)',
                  'head + chest (H2 two-camera rule 2026-11-14)')}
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
    tdir, sub, data, eps, frames, steps, hands, cams = JOBS[task]
    run = G / 'groot-runs-2x32' / task; prod = run / 'production'
    es = json.loads((run / 'early_stop.json').read_text())
    best = json.loads((prod / 'best' / 'hb_best.json').read_text())
    assert int(es['best_eval']['step']) == int(best['step']), (es['best_eval'], best)
    assert not (run / 'production-complete.json').exists(), 'trained to the end: use up_groot_notion.py'
    cks = sorted(int(d.name.split('-')[1]) for d in prod.glob('checkpoint-*') if (d / 'model.safetensors.index.json').is_file())
    last = cks[-1]
    assert last < steps and last <= int(es['stopped_at_step']), (cks, es['stopped_at_step'])
    st = G / 'hf-staging' / f'groot-{task}-{sub}'
    if st.exists():
        shutil.rmtree(st)
    picks = {best['step']: 'best (lowest in-training nMSE after half) = checkpoint kept by the early stop',
             last: 'last full checkpoint written before the early stop'}
    for s, why in sorted(picks.items()):
        d = st / f'step-{s:06d}'
        d.mkdir(parents=True)
        meta = prod / f'checkpoint-{s}'
        if meta.is_dir():
            link_tree(meta, d)
        if s == best['step'] and s != last:
            link_tree(prod / 'best', d)
        for f in ('model.safetensors.index.json', 'config.json'):
            assert (d / f).is_file(), (d, f)
        proto = dict(model='GR00T N1.7 (full fine-tune)', task_key=task, task_dir=tdir, dataset=data, episodes=eps,
                     mean_frames_per_episode=frames, hands=hands, cameras=cams,
                     stall_trim='3-factor (meta/stall_trim_3factor.json)', global_step=s, run_step=s, total_steps_planned=steps,
                     steps_rule='ceil1000(20000 x mean frames / 544.33), user 2026-11-29 (no floor)', seed=42,
                     layout='2 nodes x 8 GPUs x 32 = 512, no gradient accumulation', lr='1e-4 peak, from the N1.7 base (no continuation)',
                     selection=why, in_training_nmse_best=best if s == best['step'] else None,
                     checkpoint_rule='user 2026-11-30: ~60 pct / ~80 pct + last, best after half; stopped early at '
                                     + str(es['stopped_at_step']) + ', so released: best + last written',
                     early_stop=dict(rule=es.get('rule'), patience=es.get('patience'), warmup_steps_excluded=es.get('warmup_steps_excluded'),
                                     stopped_at_step=es.get('stopped_at_step'), best_eval=es.get('best_eval')),
                     exceptions=[], code='HumanWAM main hb_training/hb_groot (A800 mix runner, control/gc20261129/notion/mix)',
                     uploaded=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        (d / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
        sums = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}
        (d / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    logs = st / 'training_records'; logs.mkdir()
    for p in list((run / 'logs').glob('*inloop*')) + list(prod.glob('*inloop*')) + [run / 'early_stop.json']:
        if p.is_file():
            os.link(p, logs / p.name)
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    print('STAGED', st, len(local), 'files', sum(local.values()) // 2**20, 'MiB', sorted(picks), flush=True)
    if dry:
        return
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    api = HfApi(token=Path('/root/.hb-secrets/hf_token').read_text().strip())
    path = f'{tdir}/{sub}'
    try:
        exists = any(True for _ in api.list_repo_tree(REPO, path_in_repo=path))
    except EntryNotFoundError:
        exists = False
    if exists:
        raise SystemExit(f'{path} already exists on HF -> stop')
    ci = api.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=path,
                           commit_message=f'GR00T {task} (early-stopped at {es["stopped_at_step"]} of {steps}): '
                                          f'best step-{best["step"]:06d} + last step-{last:06d}')
    commit = getattr(ci, 'oid', None) or str(ci)
    remote = {e.path[len(path) + 1:]: e.size for e in api.list_repo_tree(REPO, path_in_repo=path, recursive=True)
              if getattr(e, 'size', None) is not None and not getattr(e, 'tree_id', None)}
    bad = sorted(k for k in local if remote.get(k) != local[k])
    res = dict(repo=REPO, path=path, commit=commit, steps=sorted(picks), best=best, early_stop_at=es['stopped_at_step'],
               files=len(local), size_mismatch_or_missing=bad, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (G / 'control' / 'gc20261129' / 'notion' / f'upload-groot-{task}.json').write_text(json.dumps(res, indent=1) + '\n')
    print('RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
