"""2026-11-17 FM-DiT push: upload every checkpoint the continuation runs save (runs/<id>/checkpoints/step-NNNNNN/:
model.pt EMA weights + normalizers, config.json, protocol.json) to the public humanoid-benchmark/fm-dit under
<task dir>/<variant>-cont/step-NNNNNN/ (<task dir>/<variant> = the collaborator checkpoint it started from; NNNNNN =
continuation steps). Never touches other folders. Verified after upload (LFS sha256)."""
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import HfApi

F = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109/fmdit')
TOK = Path('/root/.hb-secrets/hf_token').read_text().strip()
api = HfApi(token=TOK)
REPO = 'humanoid-benchmark/fm-dit'


def log(*a):
    with open(F / 'logs/upload.log', 'a') as f:
        f.write(time.strftime('%F %T ') + ' '.join(str(x) for x in a) + '\n')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


while True:
    try:
        for ck in sorted(F.glob('runs/*/checkpoints/step-*')):
            if ck.is_symlink() or not (ck / 'protocol.json').exists() or (ck / '.hf_uploaded').exists():
                continue
            proto = json.loads((ck / 'protocol.json').read_text())
            if sha256(ck / 'model.pt') != proto['files']['model.pt']['sha256']:
                continue  # still being written
            cfg = json.loads((ck / 'config.json').read_text())
            init = cfg['training'].get('init_from') or {}
            src = Path(init.get('path', ''))
            if str(src).startswith(str(F / 'runs')) and (src / '.hf_uploaded').exists():
                # 2026-11-17 18:2x: a further continuation of our own uploaded run: the same HF folder, steps counted on
                rel = Path((src / '.hf_uploaded').read_text().strip())
                dst = f"{rel.parent}/step-{int(rel.name.split('-')[1]) + int(ck.name.split('-')[1]):06d}"
            else:
                if not str(src).startswith(str(F / 'hf')):
                    log('SKIP_NO_INIT', ck)
                    continue
                rel = src.relative_to(F / 'hf')  # <task dir>/<variant>/step-XXXXXX
                if any(p.endswith('-cont') for p in rel.parts):  # a continuation of our own -cont upload: never published
                    log('SKIP_CONT_OF_CONT', ck)
                    continue
                dst = f'{rel.parent}-cont/{ck.name}'
            api.upload_folder(repo_id=REPO, folder_path=str(ck), path_in_repo=dst,
                              allow_patterns=['model.pt', 'config.json', 'protocol.json'],
                              commit_message=f'{dst}: FM-DiT continuation ({ck.parent.parent.name}) from {rel}')
            tree = {f.path: f for f in api.list_repo_tree(REPO, path_in_repo=dst, recursive=True, expand=True)
                    if hasattr(f, 'size')}
            r = tree.get(f'{dst}/model.pt')
            ok = r is not None and r.lfs is not None and r.lfs.sha256 == proto['files']['model.pt']['sha256']
            log('UPLOADED' if ok else 'VERIFY_FAILED', dst, 'from', ck, 'mse', cfg.get('offline_eval', {}).get('mse'))
            if ok:
                (ck / '.hf_uploaded').write_text(dst + '\n')
    except Exception as e:  # noqa: BLE001
        log('ERROR', repr(e)[:300])
    time.sleep(90)
