"""2026-11-28 user: GR00T A17 / A18 continued 8000 steps (total 12000) -> HF groot <task dir>/b512-trim3f-cont8k/, checkpoints
renamed by total step (checkpoint-6400 -> step-010400, checkpoint-8000 -> step-012000); the file set of each step follows the
existing b512-trim3f/step-004000 on HF (weights + deployment files, no resume state); plus a short training record.
Usage: up_gcont.py <G> [--dry]   (master-0: HF token in /root/.hb-secrets/hf_token; gateway in-process, no Xet)"""
import json, os, re, socket, sys, time
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi, CommitOperationAdd
G = sys.argv[1]; DRY = '--dry' in sys.argv
api = HfApi(token=open('/root/.hb-secrets/hf_token').read().strip())
RID = 'humanoid-benchmark/groot'
files = api.list_repo_files(RID)
TASKS = {'a17cr4': 'a17-unscrew-bottle', 'a18cr4': 'a18-pour-water'}
STEPS = {6400: 10400, 8000: 12000}
for key, tdir in TASKS.items():
    ref = f'{tdir}/b512-trim3f/'
    rf = [f[len(ref):] for f in files if f.startswith(ref)]
    step_ref = sorted({f.split('/', 1)[1] for f in rf if f.startswith('step-004000/')})
    top_ref = sorted(f for f in rf if '/' not in f)
    print(key, 'HF ref step files', len(step_ref), step_ref[:40], '| top', top_ref)
    root = f'{G}/groot-runs-cont/{key}-cont8k'; out = root + '/production'
    assert os.path.exists(root + '/production-complete.json'), 'not complete'
    dst = f'{tdir}/b512-trim3f-cont8k'
    assert not any(f.startswith(dst + '/') for f in files), ('already on HF', dst)
    ops = []; local = {}
    proto = {'model': 'GR00T N1.7 full fine-tune (continuation)', 'task': key, 'continued_from': f'{tdir}/b512-trim3f/step-004000',
             'steps_this_run': 8000, 'total_steps': 12000, 'save_steps': [10400, 12000], 'global_batch': 512, 'per_gpu_batch': 32, 'num_gpus': 16,
             'lr': 1e-4, 'lr_schedule': 'cosine', 'warmup_ratio': 0.05, 'weight_decay': 1e-5, 'seed': 42, 'optimizer': 'AdamW, fresh (weights only)',
             'owner': 'user 2026-11-28: peak lr = the from-scratch peak (HumanWAM bai c371dc1)', 'augmentation': 'HB aug v2 + per-sample joint bias +-2 deg + noise 0.25 deg',
             'config': 'experiment_cfg/conf.yaml', 'normalization': 'statistics.json (of the source checkpoint)'}
    pp = f'/tmp/gcont_protocol_{key}.json'; json.dump(proto, open(pp, 'w'), indent=2)
    extra = {'dataset_meta/modality.json': f'{G}/groot-data/{key}/meta/modality.json',
             'dataset_meta/hb-dataset-receipt.json': f'{G}/groot-data/{key}/hb-dataset-receipt.json',
             'training_plan.json': f'{root}/production-complete.json', 'train.log': f'{root}/logs/production.log',
             'loss_curve.csv': f'{root}/loss_curve.csv', 'protocol.json': pp}
    for own, total in STEPS.items():
        ck = f'{out}/checkpoint-{own}'
        for rel in step_ref:
            p = f'{ck}/{rel}'
            if not os.path.isfile(p):
                p = extra.get(rel) or (f'{G}/hb_groot/{rel[len("code/hb_groot/"):]}' if rel.startswith('code/hb_groot/') else p)
            if not os.path.isfile(p): print('  MISSING locally', rel, p); continue
            ops.append(CommitOperationAdd(f'{dst}/step-{total:06d}/{rel}', p)); local[f'{dst}/step-{total:06d}/{rel}'] = os.path.getsize(p)
    comp = json.load(open(root + '/production-complete.json'))
    log = open(root + '/logs/production.log', errors='replace').read()
    mse = re.findall(r'HB_INLOOP step (\d+): \S+ nMSE ([\d.]+)', log)
    rec = {'model': 'GR00T N1.7 full fine-tune', 'task_key': key, 'hf_subdir': dst,
           'continued_from': f'{tdir}/b512-trim3f/step-004000 (A800 groot-runs-2x32/{key}/production/checkpoint-4000), weights only',
           'owner_decision': 'user 2026-11-28: GR00T A17/A18 continued 8000 steps from b512-trim3f step-004000 (total 12000), peak lr 1e-4 = the from-scratch peak, warm-up 5 % (HumanWAM bai c371dc1)',
           'recipe': {'steps': 8000, 'total_steps': 12000, 'peak_lr': 1e-4, 'warmup_ratio': 0.05, 'schedule': 'cosine to 0', 'optimizer': 'AdamW, fresh',
                      'weight_decay': 1e-5, 'layout': '2 nodes x 8 GPUs x 32 per GPU = 512, no accumulation', 'seed': 42, 'augmentation': 'HB aug v2 (HB_AUG_SEED=42)',
                      'checkpoints': {'step-010400': 'continuation step 6400', 'step-012000': 'continuation step 8000'}},
           'data': comp.get('task'), 'frames': comp.get('frames'), 'production_complete': comp,
           'in_training_nmse': {int(s) + 4000: float(v) for s, v in mse}, 'launcher': 'hb_groot/groot_cont_pair_h2.sh (made from groot_pair2x32_h2_r80.sh)',
           'uploaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    rp = f'/tmp/gcont_record_{key}.json'; json.dump(rec, open(rp, 'w'), indent=1)
    ops.append(CommitOperationAdd(f'{dst}/training_record.json', rp)); local[f'{dst}/training_record.json'] = os.path.getsize(rp)
    for t in ('loss_curve.csv',):
        p = f'{root}/{t}'
        if os.path.isfile(p): ops.append(CommitOperationAdd(f'{dst}/{t}', p)); local[f'{dst}/{t}'] = os.path.getsize(p)
    print(key, 'files to upload', len(ops), 'GB', round(sum(local.values()) / 1e9, 2), 'final nMSE', mse[-1] if mse else None)
    if DRY: continue
    for attempt in range(5):
        try:
            c = api.create_commit(RID, operations=ops, commit_message=f'GR00T {tdir} b512-trim3f-cont8k: +8000 steps (total 12000), peak lr 1e-4 (user 2026-11-28)')
            print(key, 'COMMIT', c.oid); break
        except Exception as e:
            print(key, 'attempt', attempt, 'failed', repr(e)[:300]); time.sleep(60)
    info = api.model_info(RID, files_metadata=True)
    hf = {s.rfilename: s.size for s in info.siblings if s.rfilename.startswith(dst + '/')}
    bad = [p for p, n in local.items() if hf.get(p) != n]
    print(key, 'VERIFY files', len(local), 'on HF', len(hf), 'mismatch', bad[:5], 'OK' if not bad else 'BAD')
print('UPLOAD_DONE')
