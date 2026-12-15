"""2026-12-01 GR00T Notion plan A uploads (b6v7c / b7gv3c, commanded hands, 3-factor trimmed data) -> public HF
humanoid-benchmark/groot <task_dir>/<sub>/step-NNNNNN. Ships the best (lowest in-training nMSE after half) and the last
checkpoint; weights + eval/deploy metadata only (no optimizer / rng / resume state). Refuses an existing target path.
Usage (master-0): <psi0 python> up_groot_notion.py <b6v7c|b7gv3c> [--dry]"""
import hashlib, json, os, re, shutil, sys, time
from pathlib import Path

G = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109')
REPO = 'humanoid-benchmark/groot'
JOBS = {'b6v7c': ('b6-pedal-bin', 'b512-v7-cmd', 'humanoid-benchmark/b6-pedal-bin@64e19a4d', 542, 594.83, 22000),
        'b7gv3c': ('b7-green-clothes-hamper', 'b512-v3-cmd', 'humanoid-benchmark/b7-green-clothes-hamper@1abfa3fd', 421, 753.18, 28000)}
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
    tdir, sub, data, eps, frames, steps = JOBS[task]
    run = G / 'groot-runs-2x32' / task; prod = run / 'production'
    best = json.loads((prod / 'best' / 'hb_best.json').read_text())
    cks = sorted(int(d.name.split('-')[1]) for d in prod.glob('checkpoint-*') if (d / 'model.safetensors.index.json').is_file())
    last = cks[-1]
    assert last == steps, (task, cks)
    st = G / 'hf-staging' / f'groot-{task}-{sub}'
    if st.exists():
        shutil.rmtree(st)
    picks = {best['step']: 'best (lowest in-training nMSE after half)', last: 'last'}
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
                     mean_frames_per_episode=frames, hands='commanded (teleop.inspire_*_hand_cmd), rule 2026-11-27',
                     stall_trim='3-factor (meta/stall_trim_3factor.json)', global_step=s, run_step=s, total_steps=steps,
                     seed=42, layout='2 nodes x 8 GPUs x 32 = 512, no gradient accumulation', selection=why,
                     in_training_nmse_best=best if s == best['step'] else None,
                     checkpoint_rule='user 2026-11-30: ~60 % / ~80 % (rounded to 1000) + last, best after half; the ~60 % / ~80 % '
                                     'weights were not kept by this run (only metadata dirs remain), so only best + last are released',
                     early_stop='not triggered (trained to the last step)', code='HumanWAM main hb_training/hb_groot (A800)',
                     uploaded=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        (d / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
        sums = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}
        (d / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    logs = st / 'training_records'; logs.mkdir()
    for p in list((run / 'logs').glob('*inloop*')) + list(prod.glob('*inloop*')):
        if p.is_file():
            os.link(p, logs / p.name)
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    print('STAGED', st, len(local), 'files', sum(local.values()) // 2**20, 'MiB', sorted(picks), flush=True)
    if dry:
        return
    from huggingface_hub import HfApi
    api = HfApi(token=Path('/root/.hb-secrets/hf_token').read_text().strip())
    path = f'{tdir}/{sub}'
    from huggingface_hub.errors import EntryNotFoundError
    try:
        exists = any(True for _ in api.list_repo_tree(REPO, path_in_repo=path))
    except EntryNotFoundError:
        exists = False
    if exists:
        raise SystemExit(f'{path} already exists on HF -> stop')
    ci = api.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=path,
                           commit_message=f'GR00T {task} (commanded hands, 3-factor trim, {steps} steps): best step-{best["step"]:06d} + last')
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
