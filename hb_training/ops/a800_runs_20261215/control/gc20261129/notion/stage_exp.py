"""2026-12-01 (user via hb训练部署): experimental FLASH / ODE runs (Humanoid_benchmark bai 0b8175f6, --norm v2 --encoder act)
-> PRIVATE HF repo humanoid-benchmark/staging-small-20261130, folder exp0b8175f/<task>-<policy>-s30000/ for evaluation on MLP.
Ships the saved checkpoint with the lowest in-training nMSE: step-NNNNNN/{model.pt, config.json, protocol.json, SHA256SUMS}
(+ logs/inloop-mse.jsonl, SELECTION.json); never train_state. Default route upload (as stage_small2.py), remote sizes checked.
Usage (master-0): <psi0 python> stage_exp.py <job> [--dry]     job: flash_a17 | ode_b8 | ode_a18 | ode_a17"""
import hashlib, json, os, sys, time
from pathlib import Path

P = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z')
G = P / 'policies-20261109'
REPO = 'humanoid-benchmark/staging-small-20261130'
JOBS = {'flash_a17': ('flash-runs/a17cr4-b512-exp-0b8175f-s30000', 'a17cr4-flash-s30000'),
        'ode_b8': ('ode-runs/b8-b512-exp-0b8175f-s30000', 'b8-ode-s30000'),
        'ode_a18': ('ode-runs/a18cr4-b512-exp-0b8175f-s30000', 'a18cr4-ode-s30000'),
        'ode_a17': ('ode-runs/a17cr4-b512-exp-0b8175f-s30000', 'a17cr4-ode-s30000'),
        'act_b8c': ('act-runs/b8c-b512-nv2-0b8175f-s5000', 'b8-act-nv2-s5000'),
        'act_a17cr4': ('act-runs/a17cr4-b512-nv2-0b8175f-s4000', 'a17cr4-act-nv2-s4000'),
        'act_a18cr4': ('act-runs/a18cr4-b512-nv2-0b8175f-s4000', 'a18cr4-act-nv2-s4000')}
OUT = G / 'control' / 'gc20261129' / 'notion' / 'exp'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    job = sys.argv[1]; dry = '--dry' in sys.argv
    rel, name = JOBS[job]; run = P / rel
    assert (run / 'A800_DONE').exists(), f'{run} not finished'
    mse = {}
    for line in (run / 'logs' / 'inloop-mse.jsonl').read_text().splitlines():
        try:
            j = json.loads(line); mse[int(j['step'])] = float(j['nmse'])
        except Exception:
            pass
    cks = {}
    for d in (run / 'checkpoints').glob('step-*'):
        if d.is_dir() and (d / 'model.pt').is_file():
            cks[int(d.name.split('-')[1])] = d
    cand = {s: mse[s] for s in cks if s in mse}
    assert cand, (sorted(cks), 'no checkpoint with an in-training MSE')
    step = min(cand, key=lambda s: (cand[s], -s))  # lowest nMSE; a tie goes to the later step
    ck = cks[step]
    st = G / 'hf-staging' / 'staging-small-20261130-exp' / name
    sd = st / ck.name
    sd.mkdir(parents=True, exist_ok=True); (st / 'logs').mkdir(exist_ok=True)
    files = ['model.pt', 'config.json', 'protocol.json']
    for f in files:
        assert (ck / f).is_file(), (ck, f)
        if not (sd / f).exists():
            os.link(ck / f, sd / f)
    sums = {f: sha(sd / f) for f in files}
    (sd / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    src_log = run / 'logs' / 'inloop-mse.jsonl'
    if (st / 'logs' / 'inloop-mse.jsonl').exists():
        (st / 'logs' / 'inloop-mse.jsonl').unlink()
    os.link(src_log, st / 'logs' / 'inloop-mse.jsonl')
    code = (P / 'Humanoid_benchmark-bai-0b8175f' / 'HB_CODE_COMMIT').read_text().strip()
    sel = dict(job=job, source=str(run), checkpoint=ck.name, step=step, nmse=cand[step],
               saved_checkpoints_nmse={f'step-{s:06d}': cand[s] for s in sorted(cand)},
               min_nmse_any_step=min(mse.items(), key=lambda kv: kv[1]) if mse else None,
               code_commit=code, recipe=('ACT --norm v2, batch 512, seed 0 (experiment, owner 2026-11-30 / 12-01)' if job.startswith('act_') else '--norm v2 --encoder act, 30000 steps, batch 512, seed 42 (experimental, owner 2026-11-30)'),
               early_stop=(run / 'early_stop.json').is_file(), sha256=sums,
               staged=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (st / 'SELECTION.json').write_text(json.dumps(sel, indent=1) + '\n')
    print('STAGED', st, json.dumps(sel)[:400], flush=True)
    if dry:
        return
    os.environ['HF_HUB_DISABLE_XET'] = '0'
    from huggingface_hub import HfApi
    api = HfApi(token=Path('/root/.hb-secrets/hf_token').read_text().strip())
    if not api.repo_info(REPO, repo_type='model').private:
        raise SystemExit('repo is not private -> stop')
    path = f'exp0b8175f/{name}'
    ci = api.upload_folder(repo_id=REPO, repo_type='model', folder_path=str(st), path_in_repo=path,
                           commit_message=f'experimental {job} (bai 0b8175f6, norm v2 + ACT encoder): {ck.name}, lowest in-training nMSE {cand[step]:.4f}')
    commit = getattr(ci, 'oid', None) or str(ci)
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    remote = {e.path[len(path) + 1:]: e.size for e in api.list_repo_tree(REPO, repo_type='model', path_in_repo=path, recursive=True)
              if getattr(e, 'size', None) is not None and not getattr(e, 'tree_id', None)}
    bad = sorted(k for k in local if remote.get(k) != local[k])
    res = dict(repo=REPO, private=True, path=path, commit=commit, checkpoint=ck.name, nmse=cand[step], files=local,
               size_mismatch_or_missing=bad, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (OUT / f'upload-{job}.json').write_text(json.dumps(res, indent=1) + '\n')
    print('RESULT', json.dumps(res), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
