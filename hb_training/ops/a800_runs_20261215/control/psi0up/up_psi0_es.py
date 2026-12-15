"""2026-12-06 Psi-Zero uploads for EARLY-STOPPED mix runs -> public HF humanoid-benchmark/psi0 <task_dir>/<sub>/step-NNNNNN.
Companion of up_psi0_notion.py (which needs production-complete.json + exit 0 + best/hb_best.json, i.e. a run trained to its
last step). Here: es_watch stopped the run (<root>/early_stop.json); there is no best/ dir (no save-override for the task), so
the checkpoint kept by the early stop (lowest in-training nMSE among the saved checkpoints) and the last checkpoint written
are shipped (one folder when they coincide). Weights + eval/deploy metadata + training records only, no optimizer /
scheduler / rng. protocol.json per step with global_step / run_step. Refuses an existing target path.
Usage (master-0): <psi0 python> -I up_psi0_es.py <task> [--dry] [--list]"""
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
JOBS = {
    'a15v3': ('a15-hitting-nail-v3', 'b512-v3', 'A15 hitting nail (H2)',
              'humanoid-benchmark/a15-hitting-nail @139187e6 (v3, 3-factor stall trim, all 150 ep)',
              'H2: action.hb75 = body_target 31 + Sharpa hand targets 44 (same layout as the other H2 Psi-Zero runs)'),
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


def api():
    from huggingface_hub import HfApi
    return HfApi(token=Path('/root/.hb-secrets/hf_token').read_text().strip())


def one(key, dry):
    tdir, sub, bench, data, hands = JOBS[key]
    root = G / 'psi0-runs' / key / 'b512'
    es = json.loads((root / 'early_stop.json').read_text())
    assert not (root / 'production-complete.json').exists(), 'trained to the end: use up_psi0_notion.py'
    dec = json.loads((root / 'decision.json').read_text())
    runs = [p.parent for p in (root / 'train').rglob('checkpoints') if p.is_dir()]
    assert len(runs) == 1, runs
    run = runs[0]
    cks = sorted(int(p.name.split('_')[1]) for p in (run / 'checkpoints').glob('ckpt_*') if (p / 'model.safetensors').is_file())
    last = cks[-1]
    kept = int(es['kept']['step'])
    assert Path(es['kept']['path']) == run / 'checkpoints' / f'ckpt_{kept}', es['kept']
    picks = {last: ('last checkpoint written before the early stop', run / 'checkpoints' / f'ckpt_{last}' / 'model.safetensors')}
    kwhy = 'kept by the early stop (lowest in-training nMSE among the saved checkpoints; nMSE of the nearest evaluation)'
    if kept == last:
        picks[last] = (kwhy + ' = last checkpoint written', picks[last][1])
    else:
        picks[kept] = (kwhy, run / 'checkpoints' / f'ckpt_{kept}' / 'model.safetensors')
    di = data_info(key)
    st = G / 'hf-staging' / f'psi0-{key}-{sub}'
    if st.exists():
        shutil.rmtree(st)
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
                     stall_trim_3factor=di['stall_trim_3factor'], hands=hands, robot=dec.get('robot'),
                     state_dim=dec.get('state_dim'), action_dim=dec.get('action_dim'), cameras=dec.get('image_keys'),
                     global_step=s, run_step=s, total_steps_planned=dec['steps'], from_scratch='Psi0 base weights (no continuation)',
                     global_batch=512, per_gpu_batch=dec.get('per_gpu_batch'), num_gpus=16, warmup_steps=dec.get('warmup_steps'),
                     lr_schedule='cosine to 0 over the planned steps (stopped early)', seed=292285,
                     steps_rule='ceil1000(20000 x mean frames / 544.33), user 2026-11-29 (no floor)',
                     augmentation='HB aug v2 + per-joint bias +-2 deg + noise 0.25 deg (no delay / drop)',
                     layout='2 nodes x 8 GPUs x 32 = 512, no gradient accumulation', selection=why,
                     early_stop=dict(rule=es.get('rule'), patience=es.get('patience'), warmup_steps_excluded=es.get('warmup_steps_excluded'),
                                     stopped_at_step=es.get('stopped_at_step'), best_eval=es.get('best_eval'), kept=es.get('kept')),
                     exceptions=[],
                     checkpoint_rule='saved every %s steps (no save-override for this task); released: early-stop kept + last' % dec.get('save_steps'),
                     normalization='dataset_statistics.json', config='run_config.json; argv.txt / train_args.txt (launch)',
                     inference='Psi0 code (HumanWAM third_party/Psi0) + hb_psi0; load model.safetensors with run_config.json, '
                               'dataset_statistics.json, clip_pooled_cache.pt',
                     code='HumanWAM main hb_training/hb_psi0 (A800 mix runner, control/gc20261129/notion/mix)',
                     uploaded=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        (d / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
        sums = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}
        (d / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    rec = st / 'training_records'
    link(run / 'inloop-mse.jsonl', rec / 'inloop-mse.jsonl')
    link(root / 'early_stop.json', rec / 'early_stop.json')
    local = {str(p.relative_to(st)): p.stat().st_size for p in st.rglob('*') if p.is_file()}
    print('STAGED', key, st, len(local), 'files', sum(local.values()) // 2**20, 'MiB', sorted(picks), di, 'ckpts', cks, flush=True)
    if dry:
        return
    from huggingface_hub.errors import EntryNotFoundError
    a = api()
    path = f'{tdir}/{sub}'
    try:
        exists = any(True for _ in a.list_repo_tree(REPO, path_in_repo=path))
    except EntryNotFoundError:
        exists = False
    if exists:
        print('SKIP exists on HF', path, flush=True)
        return
    for attempt in range(5):
        try:
            ci = a.upload_folder(repo_id=REPO, folder_path=str(st), path_in_repo=path,
                                 commit_message=f'Psi-Zero {key} (early-stopped at {es.get("stopped_at_step")} of {dec["steps"]}): steps {sorted(picks)} (early-stop kept + last)')
            break
        except Exception as e:
            print('attempt', attempt, 'failed', repr(e)[:300], flush=True); time.sleep(120)
    else:
        raise SystemExit('upload failed ' + key)
    commit = getattr(ci, 'oid', None) or str(ci)
    remote = {e.path[len(path) + 1:]: e.size for e in a.list_repo_tree(REPO, path_in_repo=path, recursive=True)
              if getattr(e, 'size', None) is not None and not getattr(e, 'tree_id', None)}
    bad = sorted(k for k in local if remote.get(k) != local[k])
    res = dict(repo=REPO, path=path, commit=commit, steps=sorted(picks), early_stop=es.get('kept'), files=len(local),
               size_mismatch_or_missing=bad, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (OUT / f'upload-psi0-{key}.json').write_text(json.dumps(res, indent=1) + '\n')
    print('RESULT', json.dumps(res), flush=True)


def main():
    if '--list' in sys.argv:
        print('TOP', sorted(e.path for e in api().list_repo_tree(REPO)), flush=True)
        return
    dry = '--dry' in sys.argv
    for k in [x for x in sys.argv[1:] if not x.startswith('--')]:
        try:
            one(k, dry)
        except Exception as e:
            print('FAIL', k, repr(e)[:500], flush=True)
    print('ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
