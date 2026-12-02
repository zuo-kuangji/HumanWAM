"""fw_b8c_nv2_up.py <G> (2026-12-02 hb训练部署, master-0; owner: evaluate FastWAM A23 norm v2 on MLP as soon as it is trained).
Waits for fastwam/runs/b8c-nv2-s6000 to finish (complete.json, or exit-node-0 + no growth), picks the saved checkpoint with the
lowest in-training nMSE (kept saves 3600 / 4800 / 6000; a save without its own in-loop row uses the nearest row within 150 steps;
ties -> the later step), and uploads it FIRST to HF humanoid-benchmark/fastwam b8-table-wipe/b512-nv2-cmd/step-XXXXXX/ (weights +
deployment files + short record, no resume state), then the last two saves (4800 / 6000) that are not the chosen one; finally
b8-table-wipe/b512-nv2-cmd/SELECTION.json (the MLP waiter polls it). Each upload is checked file by file (size + LFS sha256).
HF token: /root/.hb-secrets/hf_token (memory only, never printed). Gateway 10.93.0.90 in this process only, Xet off.
Log: <run>/hf_upload.log; markers <run>/hf_upload_step-XXXXXX.json."""
import hashlib, json, os, re, socket, sys, time, ast
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
_o = socket.getaddrinfo


def _gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))):
        return _o('10.93.0.90', *a, **k)
    return _o(h, *a, **k)


socket.getaddrinfo = _gw
from huggingface_hub import HfApi, CommitOperationAdd  # noqa: E402

G = sys.argv[1]
FW = f'{G}/fastwam'
RUN = 'b8c-nv2-s6000'
R = f'{FW}/runs/{RUN}'
W = f'{R}/out/checkpoints/weights'
REPO = 'humanoid-benchmark/fastwam'
DST = 'b8-table-wipe/b512-nv2-cmd'
SAVES = (3600, 4800, 6000)
LOG = f'{R}/hf_upload.log'


def log(*a):
    with open(LOG, 'a') as f:
        print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *a, file=f, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def nmse_rows():
    out = {}
    p = f'{R}/out/inloop-mse.jsonl'
    if os.path.exists(p):
        for line in open(p):
            try:
                d = json.loads(line)
                out[int(d['step'])] = float(d['nmse'])
            except Exception:
                pass
    return out


log('start', os.getpid())
api = HfApi(token=open('/root/.hb-secrets/hf_token').read().strip())
t_end = time.time() + 10 * 3600
while time.time() < t_end:
    if os.path.exists(f'{R}/complete.json'):
        break
    if os.path.exists(f'{R}/logs/exit-node-0'):
        log('exit-node-0 without complete.json:', open(f'{R}/logs/exit-node-0').read().strip())
        break
    time.sleep(60)
else:
    log('gave up waiting'); sys.exit(1)
time.sleep(30)
saved = [s for s in SAVES if os.path.isfile(f'{W}/step_{s:06d}.pt')]
for s in saved:  # stable size
    while True:
        a = os.path.getsize(f'{W}/step_{s:06d}.pt'); time.sleep(20)
        if os.path.getsize(f'{W}/step_{s:06d}.pt') == a:
            break
rows = nmse_rows()
score = {}
for s in saved:
    near = sorted((abs(k - s), k) for k in rows if abs(k - s) <= 150)
    if near:
        score[s] = (rows[near[0][1]], near[0][1])
assert saved, 'no saved checkpoint'
if score:
    chosen = min(score, key=lambda s: (score[s][0], -s))
else:
    chosen = max(saved)
sel = dict(run=RUN, chosen_step=chosen, checkpoint=f'step-{chosen:06d}', nmse=score.get(chosen, (None,))[0],
           nmse_row_step=score.get(chosen, (None, None))[1], saved=saved,
           scores={f'step-{s:06d}': dict(nmse=v[0], from_row_step=v[1]) for s, v in score.items()},
           in_training_nmse=rows, rule='lowest in-training nMSE among the kept saves (rows within 150 steps; tie -> later step)',
           utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
log('selection', json.dumps({k: sel[k] for k in ('chosen_step', 'nmse', 'saved', 'scores')}))
done = json.load(open(f'{R}/complete.json')) if os.path.exists(f'{R}/complete.json') else {}
src = open(f'{FW}/FastWAM/src/fastwam/datasets/lerobot/robot_video_dataset.py').read()
prompt = ast.literal_eval(re.search(r'DEFAULT_PROMPT\s*=\s*(.+)', src).group(1).strip())
clen = re.findall(r'^\s*context_len:\s*(\d+)\s*$', open(f'{R}/out/config.yaml').read(), re.M)[0]
D = f'{FW}/data/b8cmd'
common = {'training_config.yaml': f'{R}/out/config.yaml', 'dataset_stats.json': f'{R}/out/dataset_stats.json',
          'hb_norm_v2.json': f'{R}/out/hb_norm_v2.json', 'model_config.yaml': f'{FW}/model-g1.yaml',
          'dataset_meta/hb_fastwam_interface.json': f'{D}/meta/hb_fastwam_interface.json', 'dataset_meta/info.json': f'{D}/meta/info.json',
          'dataset_meta/tasks.jsonl': f'{D}/meta/tasks.jsonl', 'inloop-mse.jsonl': f'{R}/out/inloop-mse.jsonl',
          'code/hb_fastwam_normv2.py': f'{FW}/tools/hb_fastwam_normv2.py', 'code/fastwam_task_nv2.sh': f'{G}/hb_fastwam/fastwam_task_nv2.sh',
          'code/fw_b8c_nv2_s6000.sh': f'{G}/hb_fastwam/fw_b8c_nv2_s6000.sh', 'code/hb_aug_v2.py': f'{G}/hb_groot/hb_aug_v2.py',
          'code/ad_fastwam.py': f'{G}/eval-action-mse/adapters/ad_fastwam.py', 'code/hb_fastwam_train.py': f'{FW}/tools/hb_fastwam_train.py'}
if os.path.exists(f'{R}/complete.json'):
    common['complete.json'] = f'{R}/complete.json'
lg = f'{R}/logs/node-0.log'
if os.path.exists(lg) and os.path.getsize(lg) < 50 << 20:
    common['logs/node-0.log'] = lg
for line in open(f'{D}/meta/tasks.jsonl'):
    if line.strip():
        h = hashlib.sha256(prompt.format(task=json.loads(line)['task']).encode('utf-8')).hexdigest()
        common[f'text_embeddings/{h}.t5_len{clen}.wan22ti2v5b.pt'] = f'{FW}/text-cache/all/{h}.t5_len{clen}.wan22ti2v5b.pt'
common = {k: v for k, v in common.items() if os.path.isfile(v) or log('missing (skipped)', k, v)}
order = [chosen] + [s for s in (4800, 6000) if s in saved and s != chosen]
for s in order:
    mk = f'{R}/hf_upload_step-{s:06d}.json'
    if os.path.exists(mk):
        log('already uploaded', s); continue
    files = dict(common); files['model.pt'] = f'{W}/step_{s:06d}.pt'
    tmp = f'/tmp/fw_b8c_nv2_{s}'; os.makedirs(tmp, exist_ok=True)
    proto = dict(model='FastWAM (native Gaussian flow matching, full fine-tune of the MoT DiT)', task='A23 / B8 table wipe, commanded hands',
                 data='b8-table-wipe-expert-v1 @3b2e618 (fastwam/data/b8cmd)', run=RUN, global_step=s, step=s, total_steps=6000,
                 save_steps=list(SAVES), num_gpus=32, per_gpu_batch=done.get('per_gpu_batch', 16), global_batch=done.get('global_batch', 512),
                 gradient_accumulation_steps=1, seed=42, normalization='v2 (code/hb_fastwam_normv2.py; hb_norm_v2.json lists the changed dims)',
                 in_training_nmse=score.get(s, (None,))[0], chosen_for_evaluation=(s == chosen), selection=sel['rule'],
                 inference='FastWAM_HB adapter: model.pt + training_config.yaml + dataset_stats.json + text_embeddings/ (code/ad_fastwam.py)')
    json.dump(proto, open(f'{tmp}/protocol.json', 'w'), indent=1); files['protocol.json'] = f'{tmp}/protocol.json'
    sums = {}
    for k, p in files.items():
        sums[k] = sha(p)
    open(f'{tmp}/SHA256SUMS', 'w').write(''.join(f'{v}  {k}\n' for k, v in sorted(sums.items())))
    files['SHA256SUMS'] = f'{tmp}/SHA256SUMS'; sums['SHA256SUMS'] = sha(f'{tmp}/SHA256SUMS')
    pre = f'{DST}/step-{s:06d}'
    ops = [CommitOperationAdd(f'{pre}/{k}', p) for k, p in files.items()]
    log('upload', pre, len(ops), 'files', round(os.path.getsize(files['model.pt']) / 1e9, 2), 'GB')
    for att in range(4):
        try:
            ci = api.create_commit(REPO, operations=ops, commit_message=f'FastWAM A23 b8c norm v2 {pre} (hb训练部署 2026-12-02)')
            break
        except Exception as ex:
            log('commit error', att, repr(ex)[:300]); time.sleep(60)
    else:
        raise SystemExit('upload failed')
    rev = ci.oid
    remote = {f.path[len(pre) + 1:]: f for f in api.list_repo_tree(REPO, path_in_repo=pre, recursive=True, revision=rev) if hasattr(f, 'size')}
    bad = [k for k in files if k not in remote or remote[k].size != os.path.getsize(files[k])
           or (remote[k].lfs is not None and remote[k].lfs.sha256 != sums[k])]
    if bad:
        log('VERIFY FAILED', bad); raise SystemExit('verify failed')
    json.dump(dict(step=s, revision=rev, files=len(files), sha256=sums), open(mk, 'w'), indent=1)
    log('uploaded + verified', pre, rev[:8])
    if s == chosen:
        sel['revision'] = rev
        open('/tmp/fw_b8c_nv2_SELECTION.json', 'w').write(json.dumps(sel, indent=1))
        api.upload_file(path_or_fileobj='/tmp/fw_b8c_nv2_SELECTION.json', path_in_repo=f'{DST}/SELECTION.json', repo_id=REPO,
                        commit_message='FastWAM A23 b8c norm v2: checkpoint chosen for evaluation')
        log('SELECTION.json uploaded', chosen)
log('done')
