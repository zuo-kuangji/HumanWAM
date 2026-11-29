"""2026-11-29 user: GR00T A18 continued again 8000 steps from groot-runs-cont/a18cr4-cont8k checkpoint-8000 (total 12000 -> 20000),
peak lr 3e-5, warm-up 5 %, cosine, checkpoints every 1600 (early-stop rule) -> HF groot a18-pour-water/b512-trim3f-cont8k-cont8k/.
Published: the saved checkpoint with the lowest in-training nMSE + the last one (if they coincide: the last + the ~80 % one, 6400),
renamed by total step (checkpoint-N -> step-(12000+N)); file set of each step = HF b512-trim3f-cont8k/step-012000; training record.
Usage: up_gcont2.py <G> [--dry]   (master-0: HF token in /root/.hb-secrets/hf_token; gateway in-process, no Xet)"""
import json, os, re, socket, sys, time
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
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
key, tdir, BASE = 'a18cr4', 'a18-pour-water', 12000
root = f'{G}/groot-runs-cont/{key}-cont8k-cont8k'; out = root + '/production'
assert os.path.exists(root + '/production-complete.json'), 'not complete'
ref = f'{tdir}/b512-trim3f-cont8k/step-012000/'
step_ref = sorted(f[len(ref):] for f in files if f.startswith(ref))
assert step_ref, 'no reference file set'
dst = f'{tdir}/b512-trim3f-cont8k-cont8k'
assert not any(f.startswith(dst + '/') for f in files), ('already on HF', dst)
log = open(root + '/logs/production.log', errors='replace').read()
mse = {int(s): float(v) for s, v in re.findall(r'HB_INLOOP step (\d+): \S+ nMSE ([\d.]+)', log)}
saved = sorted(int(d.split('-')[1]) for d in os.listdir(out) if re.fullmatch(r'checkpoint-\d+', d))
last = max(saved)
assert last == 8000, saved
best = min((s for s in saved if s in mse), key=lambda s: mse[s])
pub = sorted({best, last}) if best != last else [6400, 8000]
mmin = min(mse, key=mse.get)
early = {'rule': 'warm-up evaluations excluded; stop after 6 evaluations in a row (1500 steps) without a new minimum (user 2026-11-29)',
         'triggered': False, 'trained_steps': last, 'min_nmse_eval': {'run_step': mmin, 'total_step': BASE + mmin, 'nmse': mse[mmin]},
         'min_nmse_saved_checkpoint': {'run_step': best, 'total_step': BASE + best, 'nmse': mse[best]},
         'last_nmse': mse.get(last), 'note': 'the lowest evaluation (7750) is not a checkpoint step (saves every 1600); the published '
         'checkpoint with the lowest nMSE is the saved one with the lowest value'}
print('saved', saved, 'best', best, mse[best], 'min eval', mmin, mse[mmin], 'publish', pub)
comp = json.load(open(root + '/production-complete.json'))
proto = {'model': 'GR00T N1.7 full fine-tune (second continuation)', 'task': key, 'continued_from': f'{tdir}/b512-trim3f-cont8k/step-012000',
         'steps_this_run': 8000, 'total_steps': BASE + 8000, 'published_steps': [BASE + s for s in pub], 'global_batch': 512, 'per_gpu_batch': 32,
         'num_gpus': 16, 'lr': 3e-5, 'lr_schedule': 'cosine', 'warmup_ratio': 0.05, 'weight_decay': 1e-5, 'seed': 42,
         'optimizer': 'AdamW, fresh (weights only)', 'save_every': 1600,
         'owner': 'user 2026-11-29: 「GR00T在A18上再续训8000步，然后A17就从4000步版本开始续训16000步」; peak 3e-5 (0.3 x), registered in section 7 of REPRODUCIBILITY.md',
         'augmentation': 'HB aug v2 + per-sample joint bias +-2 deg + noise 0.25 deg (HB_AUG_SEED=42)', 'early_stop': early,
         'config': 'experiment_cfg/conf.yaml', 'normalization': 'statistics.json (of the source checkpoint)'}
extra = {'dataset_meta/modality.json': f'{G}/groot-data/{key}/meta/modality.json',
         'dataset_meta/hb-dataset-receipt.json': f'{G}/groot-data/{key}/hb-dataset-receipt.json',
         'training_plan.json': f'{root}/production-complete.json', 'train.log': f'{root}/logs/production.log',
         'loss_curve.csv': f'{root}/loss_curve.csv'}
ops = []; local = {}; miss = []
for own in pub:
    total = BASE + own
    pps = f'/tmp/gcont2_protocol_{key}_{total}.json'
    json.dump(dict(proto, global_step=total, run_step=own, nmse_at_step=mse.get(own)), open(pps, 'w'), indent=2, ensure_ascii=False)
    extra['protocol.json'] = pps
    ck = f'{out}/checkpoint-{own}'
    for rel in step_ref:
        p = f'{ck}/{rel}'
        if not os.path.isfile(p):
            p = extra.get(rel) or (f'{G}/hb_groot/{rel[len("code/hb_groot/"):]}' if rel.startswith('code/hb_groot/') else p)
        if not os.path.isfile(p): miss.append((own, rel)); continue
        ops.append(CommitOperationAdd(f'{dst}/step-{total:06d}/{rel}', p)); local[f'{dst}/step-{total:06d}/{rel}'] = os.path.getsize(p)
print('MISSING', miss)
rec = {'model': 'GR00T N1.7 full fine-tune', 'task_key': key, 'hf_subdir': dst,
       'continued_from': f'{tdir}/b512-trim3f-cont8k/step-012000 (A800 groot-runs-cont/{key}-cont8k/production/checkpoint-8000), weights only',
       'owner_decision': proto['owner'],
       'recipe': {'steps': 8000, 'total_steps': BASE + 8000, 'peak_lr': 3e-5, 'warmup_ratio': 0.05, 'schedule': 'cosine to 0', 'optimizer': 'AdamW, fresh',
                  'weight_decay': 1e-5, 'layout': '2 nodes x 8 GPUs x 32 per GPU = 512, no accumulation', 'seed': 42, 'save_every': 1600,
                  'checkpoints': {f'step-{BASE + s:06d}': f'continuation step {s}, nMSE {mse.get(s)}' for s in pub}},
       'early_stop': early, 'data': comp.get('task'), 'frames': comp.get('frames'), 'production_complete': comp,
       'in_training_nmse': {BASE + s: v for s, v in sorted(mse.items())}, 'launcher': 'hb_groot/groot_cont2_pair_h2.sh',
       'uploaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
rp = f'/tmp/gcont2_record_{key}.json'; json.dump(rec, open(rp, 'w'), indent=1, ensure_ascii=False)
ops.append(CommitOperationAdd(f'{dst}/training_record.json', rp)); local[f'{dst}/training_record.json'] = os.path.getsize(rp)
if os.path.isfile(f'{root}/loss_curve.csv'):
    ops.append(CommitOperationAdd(f'{dst}/loss_curve.csv', f'{root}/loss_curve.csv')); local[f'{dst}/loss_curve.csv'] = os.path.getsize(f'{root}/loss_curve.csv')
print('ref files/step', len(step_ref), 'ops', len(ops), 'GB', round(sum(local.values()) / 1e9, 2))
if DRY or miss:
    print('DRY_DONE' if not miss else 'STOP_MISSING'); sys.exit(0 if not miss else 3)
for attempt in range(5):
    try:
        c = api.create_commit(RID, operations=ops, commit_message=f'GR00T {tdir} b512-trim3f-cont8k-cont8k: +8000 steps (total 20000), peak 3e-5, published {[BASE + s for s in pub]} (user 2026-11-29)')
        print('COMMIT', c.oid); break
    except Exception as e:
        print('attempt', attempt, 'failed', repr(e)[:300]); time.sleep(60)
info = api.model_info(RID, files_metadata=True)
hf = {s.rfilename: s.size for s in info.siblings if s.rfilename.startswith(dst + '/')}
bad = [p for p, n in local.items() if hf.get(p) != n]
print('VERIFY files', len(local), 'on HF', len(hf), 'mismatch', bad[:5], 'OK' if not bad else 'BAD')
print('UPLOAD_DONE')
