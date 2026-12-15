"""2026-11-29: Psi-Zero A17 / A18 continued 8000 steps (total 12000) -> HF psi0 <task dir>/b512-trim3f-cont8k/, checkpoints
renamed by total step (ckpt_6400 -> step-010400, ckpt_8000 -> step-012000); file set of each step follows the existing
b512-trim3f/step-004000 on HF (weights + deployment files, no resume state) plus a short training record.
Usage: up_pcont.py <G> <task key> [--dry]   (master-0: token /root/.hb-secrets/hf_token; gateway in-process incl. HF S3)"""
import json, os, re, socket, sys, time
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    ok = hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com')))
    return _o('10.93.0.90', *a, **k) if ok else _o(h, *a, **k)
socket.getaddrinfo = gw
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
from huggingface_hub import HfApi, CommitOperationAdd
G, key = sys.argv[1], sys.argv[2]; DRY = '--dry' in sys.argv
api = HfApi(token=open('/root/.hb-secrets/hf_token').read().strip())
RID = 'humanoid-benchmark/psi0'
tdir = {'a17cr4': 'a17-unscrew-bottle', 'a18cr4': 'a18-pour-water'}[key]
STEPS = {6400: 10400, 8000: 12000}
files = api.list_repo_files(RID)
ref = f'{tdir}/b512-trim3f/step-004000/'
step_ref = sorted(f[len(ref):] for f in files if f.startswith(ref))
print(key, 'HF ref step files', step_ref)
root = f'{G}/psi0-runs/{key}/cont8k'
ex = open(root + '/logs/prod-node-0.exit').read().strip()
assert ex == '0' and os.path.exists(root + '/production-complete.json'), ('not complete', ex)
runs = [os.path.dirname(os.path.join(dp)) for dp, dn, fn in os.walk(root + '/train') if os.path.basename(dp) == 'checkpoints']
assert len(runs) == 1, runs
run = runs[0]
dst = f'{tdir}/b512-trim3f-cont8k'
assert not any(f.startswith(dst + '/') for f in files), ('already on HF', dst)
dec = json.load(open(root + '/decision.json'))
log = open(root + '/logs/node-0.log', errors='replace').read()
mse = re.findall(r'HB_INLOOP psi0 step (\d+): \S+ nMSE ([\d.]+)', log)
proto = {'model': 'Psi-Zero (Psi0 action expert, flow matching), continuation', 'task': key,
         'continued_from': f'{tdir}/b512-trim3f/step-004000 (weights only, fresh optimizer)',
         'steps_this_run': 8000, 'total_steps': 12000, 'save_steps': [10400, 12000], 'global_batch': 512, 'per_gpu_batch': 32,
         'num_gpus': 16, 'warmup_steps': 400, 'lr_schedule': 'cosine to 0',
         'learning_rates': {'action_header': 1e-4, 'mm_projector': 1e-4, 'vision_tower': 1e-5, 'lang_backbone': 1e-6},
         'seed': 292285, 'augmentation': 'HB aug v2 + per-sample joint bias +-2 deg + noise 0.25 deg (no delay / drop)',
         'frames': dec.get('frames'), 'state_dim': dec.get('state_dim'), 'action_dim': dec.get('action_dim'),
         'cameras': dec.get('image_keys'), 'normalization': 'dataset_statistics.json (same statistics as the source run)',
         'config': 'run_config.json (full training config); argv.txt (launch arguments)',
         'inference': 'Psi0 code (third_party/Psi0) plus code/hb_psi0; load model.safetensors with run_config.json, '
                      'dataset_statistics.json, clip_pooled_cache.pt.',
         'owner': '2026-11-28 user: Psi-Zero A17 / A18 continued 8000 steps, peak lr = the from-scratch peaks'}
pp = f'/tmp/pcont_protocol_{key}.json'; json.dump(proto, open(pp, 'w'), indent=2)
extra = {'training_plan.json': root + '/decision.json', 'train.log': root + '/logs/node-0.log',
         'train_args.txt': root + '/train_args.txt', 'protocol.json': pp}
ops = []; local = {}
for own, total in STEPS.items():
    for rel in step_ref:
        p = f'{run}/checkpoints/ckpt_{own}/{rel}' if rel == 'model.safetensors' else extra.get(rel, f'{run}/{rel}')
        if not os.path.isfile(p): print('  MISSING locally', rel, p); continue
        ops.append(CommitOperationAdd(f'{dst}/step-{total:06d}/{rel}', p)); local[f'{dst}/step-{total:06d}/{rel}'] = os.path.getsize(p)
rec = {'model': 'Psi-Zero', 'task_key': key, 'hf_subdir': dst, 'run_dir': root,
       'continued_from': f'{tdir}/b512-trim3f/step-004000 (A800 psi0-runs/{key}/b512 ckpt_4000), weights only',
       'owner_decision': '2026-11-28 user: Psi-Zero A17 / A18 continued 8000 steps like GR00T (peak = the from-scratch peaks)',
       'recipe': {k: proto[k] for k in ('steps_this_run', 'total_steps', 'global_batch', 'per_gpu_batch', 'num_gpus',
                                        'warmup_steps', 'learning_rates', 'seed', 'augmentation')},
       'layout': '2 nodes x 8 GPUs x 32 per GPU = 512, no accumulation',
       'checkpoints': {'step-010400': 'continuation step 6400', 'step-012000': 'continuation step 8000'},
       'in_training_nmse': {int(s) + 4000: float(v) for s, v in mse}, 'launcher': 'hb_b512/psi0_cont8k.sh',
       'uploaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
rp = f'/tmp/pcont_record_{key}.json'; json.dump(rec, open(rp, 'w'), indent=1)
ops.append(CommitOperationAdd(f'{dst}/training_record.json', rp)); local[f'{dst}/training_record.json'] = os.path.getsize(rp)
print(key, 'files to upload', len(ops), 'GB', round(sum(local.values()) / 1e9, 2), 'final nMSE', mse[-1] if mse else None)
if DRY: sys.exit(0)
for attempt in range(5):
    try:
        c = api.create_commit(RID, operations=ops, commit_message=f'Psi-Zero {tdir} b512-trim3f-cont8k: +8000 steps (total 12000), peak = from-scratch lr (user 2026-11-28)')
        print(key, 'COMMIT', c.oid); break
    except Exception as e:
        print(key, 'attempt', attempt, 'failed', repr(e)[:300]); time.sleep(60)
info = api.model_info(RID, files_metadata=True)
hf = {s.rfilename: s.size for s in info.siblings if s.rfilename.startswith(dst + '/')}
bad = [p for p, n in local.items() if hf.get(p) != n]
print(key, 'VERIFY files', len(local), 'on HF', len(hf), 'mismatch', bad[:5], 'OK' if not bad else 'BAD')
print('UPLOAD_DONE')
