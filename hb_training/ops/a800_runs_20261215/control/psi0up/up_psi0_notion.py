"""2026-12-05 Psi-Zero mix (Notion plan) uploads -> public HF humanoid-benchmark/psi0 <task_dir>/<sub>/step-NNNNNN.
Same rule as up_groot_notion.py (GR00T b6v7c / b7gv3c, 2026-12-01): ship the best (lowest in-training nMSE after half,
psi0-runs/<task>/b512/best) and the last checkpoint; weights + eval/deploy metadata + training records only, no
optimizer / scheduler / rng. protocol.json per step with global_step / run_step. Refuses an existing target path.
Missed by the mix runner (no auto-upload hook); found by the A800 handover session 2026-12-05.
Usage (master-0): <psi0 python> up_psi0_notion.py <task|all> [--dry]"""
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
REPO = 'humanoid-benchmark/psi0'
OUT = G / 'control' / 'psi0up'
EXC_B5 = ('data not 3-factor trimmed: humanoid-benchmark/b5-chair-push-expert-v1 @b85b7e9f has no stall_trim_3factor.json; '
          'user 2026-11-29: the same untrimmed full B5 data as the other A22 models, for comparability '
          '(HumanWAM main REPRODUCIBILITY section 7 / protocol.yaml exceptions)')
# key: (task_dir, sub, benchmark task, dataset)
JOBS = {
    'b6v7c': ('b6-pedal-bin', 'b512-v7-cmd', 'B6 pedal bin', 'humanoid-benchmark/b6-pedal-bin @64e19a4d (v7, 542 ep)'),
    'b7gv3c': ('b7-green-clothes-hamper', 'b512-v3-cmd', 'B7 green clothes hamper', 'humanoid-benchmark/b7-green-clothes-hamper @1abfa3fd (v3, 421 ep)'),
    'a3v4pc': ('a3-fridge-open-v4', 'b512-v4-cmd', 'A3 fridge open', 'humanoid-benchmark/a3-fridge-open-expert-v4 @fe89f5b3'),
    'a7v4pc': ('a7-cabinet-close-v4', 'b512-v4-cmd', 'A7 cabinet close', 'humanoid-benchmark/a7-cabinet-close-expert-v4 @d3ec8057'),
    'b5c': ('b5-chair-push', 'b512-cmd', 'A22 chair push (B5 data)', 'humanoid-benchmark/b5-chair-push-expert-v1 @b85b7e9f (all 100 ep)'),
    'b8c': ('b8-table-wipe', 'b512-cmd', 'A23 table wipe (B8 data)', 'humanoid-benchmark/b8-table-wipe-expert-v1 @3b2e618'),
    'basketv2c': ('a20-basket-transfer', 'b512-trimv2-cmd', 'A20 basket transfer', 'humanoid-benchmark/a20-basket-transfer-pre-reach-trim-expert-v2 @c4df4d40'),
    'a10v3c': ('a10-trolley-push-v3', 'b512-cmd', 'A10 trolley push', 'humanoid-benchmark/a10-trolley-push-expert-v3 @6e410c5 (148 ep)'),
}
RUN_FILES = ('argv.txt', 'clip_pooled_cache.pt', 'dataset_statistics.json', 'envs.txt', 'hb_init_report.json',
             'hb_metrics.jsonl', 'run_config.json')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def data_info(key):
    """episodes and 3-factor-trim flag from the local LeRobot copy named in hb_psi0/prepare_data.py."""
    src = (G / 'hb_psi0' / 'prepare_data.py').read_text()
    m = re.search(r'"%s":\s*\(P / "([^"]+)"' % re.escape(key), src)
    out = {'episodes': None, 'stall_trim_3factor': None, 'local_copy': None}
    if not m:
        return out
    for cand in list(G.parent.glob('*/' + m.group(1))) + list(G.glob('*/' + m.group(1))) + [G.parent / m.group(1)]:
        meta = cand / 'meta' if (cand / 'meta' / 'info.json').is_file() else cand.parent / 'meta'
        if (meta / 'info.json').is_file():
            out['local_copy'] = str(cand.parent)
            out['episodes'] = json.loads((meta / 'info.json').read_text()).get('total_episodes')
            out['stall_trim_3factor'] = (meta / 'stall_trim_3factor.json').is_file()
            break
    return out


def link(p, q):
    q.parent.mkdir(parents=True, exist_ok=True)
    if not q.exists():
        os.link(p, q)


def one(key, dry):
    tdir, sub, bench, data = JOBS[key]
    root = G / 'psi0-runs' / key / 'b512'
    assert (root / 'logs' / 'prod-node-0.exit').read_text().strip() == '0' and (root / 'production-complete.json').is_file(), 'not complete'
    dec = json.loads((root / 'decision.json').read_text())
    runs = [p.parent for p in (root / 'train').rglob('checkpoints') if p.is_dir()]
    assert len(runs) == 1, runs
    run = runs[0]
    last = dec['steps']
    assert (run / 'checkpoints' / f'ckpt_{last}' / 'model.safetensors').is_file(), 'no last ckpt'
    best = json.loads((root / 'best' / 'hb_best.json').read_text())
    assert Path(best['project_dir']) == run, (best['project_dir'], run)
    di = data_info(key)
    picks = {last: ('last', run / 'checkpoints' / f'ckpt_{last}' / 'model.safetensors')}
    if best['step'] != last:
        picks[best['step']] = ('best (lowest in-training nMSE after half of the steps)', root / 'best' / 'model.safetensors')
    else:
        picks[last] = ('last = best (lowest in-training nMSE after half of the steps)', picks[last][1])
    inl = []
    if (run / 'inloop-mse.jsonl').is_file():
        for l in open(run / 'inloop-mse.jsonl'):
            try:
                inl.append(json.loads(l))
            except Exception:
                pass
    st = G / 'hf-staging' / f'psi0-{key}-{sub}'
    if st.exists():
        shutil.rmtree(st)
    exc = [EXC_B5] if key == 'b5c' else []
    for s, (why, w) in sorted(picks.items()):
        d = st / f'step-{s:06d}'
        link(w, d / 'model.safetensors')
        for f in RUN_FILES:
            if (run / f).is_file():
                link(run / f, d / f)
        link(root / 'logs' / 'node-0.log', d / 'train.log')
        link(root / 'train_args.txt', d / 'train_args.txt')
        link(root / 'decision.json', d / 'training_plan.json')
        proto = dict(model='Psi-Zero (Psi0 action expert, flow matching)', task_key=key, task_dir=tdir, benchmark_task=bench,
                     dataset=data, episodes=di['episodes'], frames=dec.get('frames'),
                     mean_frames_per_episode=(round(dec['frames'] / di['episodes'], 2) if di['episodes'] else None),
                     stall_trim_3factor=di['stall_trim_3factor'],
                     hands='commanded (teleop.inspire_*_hand_cmd, layout g1cmd), rule 2026-11-27',
                     state_dim=dec.get('state_dim'), action_dim=dec.get('action_dim'), cameras=dec.get('image_keys'),
                     global_step=s, run_step=s, total_steps=last, from_scratch='Psi0 base weights (no continuation)',
                     global_batch=512, per_gpu_batch=dec.get('per_gpu_batch'), num_gpus=16, warmup_steps=dec.get('warmup_steps'),
                     lr_schedule='cosine to 0', seed=292285,
                     steps_rule='ceil1000(20000 x mean frames / 544.33), user 2026-11-29 (no floor)',
                     augmentation='HB aug v2 + per-joint bias +-2 deg + noise 0.25 deg (no delay / drop)',
                     layout='2 nodes x 8 GPUs x 32 = 512, no gradient accumulation', selection=why,
                     in_training_nmse_best=best, exceptions=exc,
                     checkpoint_rule='user 2026-11-30: ~60 % / ~80 % / last kept on the cluster; released per the GR00T '
                                     'Notion uploads: best after half + last',
                     early_stop='not triggered (trained to the last step)',
                     normalization='dataset_statistics.json', config='run_config.json; argv.txt / train_args.txt (launch)',
                     inference='Psi0 code (HumanWAM third_party/Psi0) + hb_psi0; load model.safetensors with run_config.json, '
                               'dataset_statistics.json, clip_pooled_cache.pt',
                     code='HumanWAM main hb_training/hb_psi0 (A800 mix runner, control/gc20261129/notion/mix)',
                     uploaded=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        (d / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
        sums = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}
        (d / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    rec = st / 'training_records'
    for f in ('inloop-mse.jsonl',):
        if (run / f).is_file():
            link(run / f, rec / f)
    link(root / 'best' / 'hb_best.json', rec / 'hb_best.json')
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    print('STAGED', key, st, len(local), 'files', sum(local.values()) // 2**20, 'MiB', sorted(picks), di, 'inloop', len(inl), flush=True)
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
        print('SKIP exists on HF', path, flush=True)
        return
    for attempt in range(5):
        try:
            ci = api.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=path,
                                   commit_message=f'Psi-Zero {key} (commanded hands, {last} steps): steps {sorted(picks)} (best after half + last)')
            break
        except Exception as e:
            print('attempt', attempt, 'failed', repr(e)[:300], flush=True); time.sleep(120)
    else:
        raise SystemExit('upload failed ' + key)
    commit = getattr(ci, 'oid', None) or str(ci)
    remote = {e.path[len(path) + 1:]: e.size for e in api.list_repo_tree(REPO, path_in_repo=path, recursive=True)
              if getattr(e, 'size', None) is not None and not getattr(e, 'tree_id', None)}
    bad = sorted(k for k in local if remote.get(k) != local[k])
    res = dict(repo=REPO, path=path, commit=commit, steps=sorted(picks), best=best, files=len(local), size_mismatch_or_missing=bad,
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (OUT / f'upload-psi0-{key}.json').write_text(json.dumps(res, indent=1) + '\n')
    print('RESULT', json.dumps(res), flush=True)


def main():
    dry = '--dry' in sys.argv
    keys = [a for a in sys.argv[1:] if not a.startswith('--')]
    if keys == ['all']:
        keys = ['b6v7c', 'b7gv3c', 'a3v4pc', 'a7v4pc', 'b5c', 'b8c', 'basketv2c']
    for k in keys:
        try:
            one(k, dry)
        except Exception as e:
            print('FAIL', k, repr(e)[:500], flush=True)
    print('ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
