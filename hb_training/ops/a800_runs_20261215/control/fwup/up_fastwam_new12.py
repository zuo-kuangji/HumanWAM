"""up_fastwam_new12.py [--dry] [task ...] (2026-12-14 hb, master-0). Auto-upload of the six new-task FastWAM runs (mix/fastwam_new12.tab)
to HF humanoid-benchmark/fastwam <task dir>/b512-nv2-cmd/step-XXXXXX/, same file set as hb_fastwam/fw_b8c_nv2_up.py (A23).
Daemon: every 5 min, a run with complete.json -> best after half + last step; with early_stop.json -> kept + last save.
Weights + deployment files + short record, no resume state. Every file checked after upload (size, LFS sha256).
--dry: list what would be uploaded for the given tasks and exit (task b8c = the finished A23 run, dry test only).
Token from /root/.hb-secrets/hf_token (never printed). Gateway in this process only, Xet off. Log: control/fwup/up_fastwam_new12.log"""
import ast, hashlib, json, os, re, socket, sys, time
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
_o = socket.getaddrinfo
def _gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))):
        return _o('10.93.0.90', *a, **k)
    return _o(h, *a, **k)
socket.getaddrinfo = _gw
from huggingface_hub import HfApi, CommitOperationAdd
G = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109'
FW, REPO, SUB = f'{G}/fastwam', 'humanoid-benchmark/fastwam', 'b512-nv2-cmd'
HB = 'humanoid-benchmark/'
TASKS = {  # task: (steps, HF dir, name, dataset)
    'a12c': (26000, 'a12-parcel-through-bedroom-door', 'A12 parcel through bedroom door', HB + 'a12-parcel-through-bedroom-door @9b5c20c9'),
    'a4c': (29000, 'a4-garment-off-rack-expert-v1', 'A4 garment off rack', HB + 'a4-garment-off-rack-expert-v1 @a9fc974'),
    'a28c': (49000, 'a28-cabinet-to-window-table-30hz', 'A28 cabinet to window table', HB + 'a28-cabinet-to-window-table-30hz @9fd6b15'),
    'a16t': (57000, 'a16-drive-screw', 'A16 drive screw (H2)', HB + 'a16-drive-screw @f88436ff'),
    'b17c': (102000, 'b17-tray-carry-bar-expert-v2', 'B17 tray carry bar', HB + 'b17-tray-carry-bar-expert-v2 @9c2b29b'),
    'a19t': (111000, 'a19-screw-bottle', 'A19 screw bottle (H2)', HB + 'a19-screw-bottle @99d7abe0')}
DRY = '--dry' in sys.argv
WANT = [a for a in sys.argv[1:] if not a.startswith('-')] or list(TASKS)
if DRY:
    TASKS['b8c'] = (6000, 'b8-table-wipe', 'dry test', 'b8-table-wipe-expert-v1')
LOG = f'{G}/control/fwup/up_fastwam_new12.log'
def log(*a):
    line = time.strftime('%Y-%m-%dT%H:%M:%SZ ', time.gmtime()) + ' '.join(str(x) for x in a)
    print(line, flush=True) if DRY else open(LOG, 'a').write(line + '\n')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
def stable(p):
    while True:
        a = os.path.getsize(p); time.sleep(2 if DRY else 30)
        if os.path.getsize(p) == a:
            return
def collect(t):
    steps, hf, name, data = TASKS[t]
    R = f'{FW}/runs/{t}-nv2-s{steps}'; W = f'{R}/out/checkpoints/weights'
    es = json.load(open(f'{R}/early_stop.json')) if os.path.exists(f'{R}/early_stop.json') else None
    if not es and not os.path.exists(f'{R}/complete.json'):
        return None
    rows = {}
    for line in open(f'{R}/out/inloop-mse.jsonl'):
        try:
            d = json.loads(line); rows[int(d['step'])] = float(d['nmse'])
        except Exception:
            pass
    cks = {int(m.group(1)): f'{W}/{x}' for x in os.listdir(W) for m in [re.fullmatch(r'step_(\d+)\.pt', x)] if m}
    last = max(cks); pick = {last: 'last save'}
    bj = f'{R}/best/hb_best.json'
    if os.path.exists(bj):
        b = int(json.load(open(bj))['step']); cks.setdefault(b, f'{R}/best/step_{b:06d}.pt')
        pick[b] = 'lowest in-training nMSE after half' + (' + last save' if b == last else '')
    elif es:
        pick.setdefault(int(es['kept']['step']), 'kept at early stop')
    prof = json.load(open(f'{FW}/data/{t}/meta/hb_fastwam_interface.json')) if t != 'b8c' else json.load(open(f'{FW}/data/b8cmd/meta/hb_fastwam_interface.json'))
    D = f"{FW}/data/{'b8cmd' if t == 'b8c' else t}"
    src = open(f'{FW}/FastWAM/src/fastwam/datasets/lerobot/robot_video_dataset.py').read()
    prompt = ast.literal_eval(re.search(r'DEFAULT_PROMPT\s*=\s*(.+)', src).group(1).strip())
    clen = re.findall(r'^\s*context_len:\s*(\d+)\s*$', open(f'{R}/out/config.yaml').read(), re.M)[0]
    M = f'{G}/control/gc20261129/notion/mix'
    c = {'training_config.yaml': f'{R}/out/config.yaml', 'dataset_stats.json': f'{R}/out/dataset_stats.json',
         'hb_norm_v2.json': f'{R}/out/hb_norm_v2.json', 'model_config.yaml': f"{FW}/model-{prof['profile']}.yaml",
         'dataset_meta/hb_fastwam_interface.json': f'{D}/meta/hb_fastwam_interface.json', 'dataset_meta/info.json': f'{D}/meta/info.json',
         'dataset_meta/tasks.jsonl': f'{D}/meta/tasks.jsonl', 'inloop-mse.jsonl': f'{R}/out/inloop-mse.jsonl',
         'code/hb_fastwam_normv2.py': f'{FW}/tools/hb_fastwam_normv2.py', 'code/hb_fastwam_saves.py': f'{FW}/tools/hb_fastwam_saves.py',
         'code/fastwam_task_nv2.sh': f'{G}/hb_fastwam/fastwam_task_nv2.sh', 'code/fastwam_new12.sh': f'{M}/fastwam_new12.sh',
         'code/fastwam_new12.tab': f'{M}/fastwam_new12.tab', 'code/hb_aug_v2.py': f'{G}/hb_groot/hb_aug_v2.py',
         'code/ad_fastwam.py': f'{G}/eval-action-mse/adapters/ad_fastwam.py', 'code/hb_fastwam_train.py': f'{FW}/tools/hb_fastwam_train.py'}
    for line in open(f'{D}/meta/tasks.jsonl'):
        if line.strip():
            h = hashlib.sha256(prompt.format(task=json.loads(line)['task']).encode('utf-8')).hexdigest()
            c[f'text_embeddings/{h}.t5_len{clen}.wan22ti2v5b.pt'] = f'{FW}/text-cache/all/{h}.t5_len{clen}.wan22ti2v5b.pt'
    miss = [k for k, p in c.items() if not os.path.isfile(p)]
    assert not miss, ('missing', miss)  # a deployable upload needs all of them
    for k, p in (('complete.json', f'{R}/complete.json'), ('early_stop.json', f'{R}/early_stop.json'), ('logs/node-0.log', f'{R}/logs/node-0.log')):
        if os.path.isfile(p) and os.path.getsize(p) < 50 << 20:
            c[k] = p
    return dict(R=R, steps=steps, hf=hf, name=name, data=data, es=es, rows=rows, cks=cks, pick=pick, common=c, iface=prof)
def upload(t, api):
    c = collect(t)
    if c is None:
        return False
    for s, why in sorted(c['pick'].items()):
        mk = f"{c['R']}/hf_upload_step-{s:06d}.json"; pre = f"{c['hf']}/{SUB}/step-{s:06d}"
        if os.path.exists(mk) and not DRY:
            continue
        files = dict(c['common']); files['model.pt'] = c['cks'][s]; stable(files['model.pt'])
        near = min(c['rows'], key=lambda k: abs(k - s)) if c['rows'] else None
        es = c['es']
        proto = dict(model='FastWAM (native Gaussian flow matching, full fine-tune of the MoT DiT)', task=c['name'], data=f"{c['data']} (fastwam/data/{t})",
                     run=os.path.basename(c['R']), global_step=s, step=s, total_steps=c['steps'], checkpoint_role=why,
                     stopped_at_step=es['stopped_at_step'] if es else c['steps'], early_stopped=bool(es), num_gpus=32, per_gpu_batch=16, global_batch=512,
                     gradient_accumulation_steps=1, seed=42, lr=1e-4, interface=c['iface'], augmentation='hb-aug-v2-20261109 + proprio perturbation, no delay / drop',
                     normalization='v2 (code/hb_fastwam_normv2.py; hb_norm_v2.json lists the changed dims)',
                     in_training_nmse=c['rows'].get(near), in_training_nmse_step=near,
                     inference='FastWAM_HB adapter: model.pt + training_config.yaml + dataset_stats.json + text_embeddings/ (code/ad_fastwam.py)')
        log(t, 'upload' if not DRY else 'DRY', pre, why, len(files) + 2, 'files', round(os.path.getsize(files['model.pt']) / 1e9, 2), 'GB nmse', proto['in_training_nmse'])
        if DRY:
            print(json.dumps(proto, indent=1), *sorted(files), sep='\n'); continue
        tmp = f'/tmp/fwup_{t}_{s}'; os.makedirs(tmp, exist_ok=True)
        json.dump(proto, open(f'{tmp}/protocol.json', 'w'), indent=1); files['protocol.json'] = f'{tmp}/protocol.json'
        sums = {k: sha(p) for k, p in files.items()}
        with open(f'{tmp}/SHA256SUMS', 'w') as f:
            f.write(''.join(f'{v}  {k}\n' for k, v in sorted(sums.items())))
        files['SHA256SUMS'] = f'{tmp}/SHA256SUMS'; sums['SHA256SUMS'] = sha(files['SHA256SUMS'])
        ci = api.create_commit(REPO, operations=[CommitOperationAdd(f'{pre}/{k}', p) for k, p in files.items()],
                               commit_message=f"FastWAM {c['name']} {pre} ({why})")
        rem = {f.path[len(pre) + 1:]: f for f in api.list_repo_tree(REPO, path_in_repo=pre, recursive=True, revision=ci.oid) if hasattr(f, 'size')}
        bad = [k for k in files if k not in rem or rem[k].size != os.path.getsize(files[k]) or (rem[k].lfs is not None and rem[k].lfs.sha256 != sums[k])]
        assert not bad, ('verify failed', bad)
        json.dump(dict(step=s, role=why, revision=ci.oid, files=len(files), sha256=sums), open(mk, 'w'), indent=1)
        log(t, 'uploaded + verified', pre, ci.oid[:8])
    return True
if DRY:
    for t in WANT:
        print(t, 'ok' if upload(t, None) else 'not finished yet')
    sys.exit(0)
log('start pid', os.getpid(), WANT)
api = HfApi(token=open('/root/.hb-secrets/hf_token').read().strip())
left = list(WANT)
while left:
    for t in list(left):
        try:
            if upload(t, api):
                log(t, 'DONE'); left.remove(t)
        except Exception as e:
            log(t, 'error, retry in 5 min', repr(e)[:400])
    time.sleep(300)
log('all done')
