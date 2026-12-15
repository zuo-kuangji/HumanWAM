# A800 copy (2026-11-25): only the hardware string differs from /mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/hf-tools-hb-baselines-20261125/stage_hb_baselines.py
"""stage_hb_baselines.py RUN STAGE TARGET TRAIN_LOG LAUNCH DATA_TEXT [--exception TEXT ...] (2026-11-24): stage one
hb_baselines training run (ACT or FLASH) for HF (hb_baselines/1 format): the last two checkpoints under
STAGE/TARGET/step-NNNNNN (model.pt, config.json, protocol.json with the data, recipe, layout, in-training MSE curve and
reproducibility fields, SHA256SUMS); training records and a code snapshot in the last checkpoint's training_records/;
no resume state. TARGET is the repo path, e.g. b7-black-clothes-hamper/b512-leaddrop."""
import argparse, hashlib, io, json, os, re, shutil, subprocess, tarfile
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ('run', 'stage', 'target', 'train_log', 'launch', 'data_text'):
    ap.add_argument(k)
ap.add_argument('--exception', action='append', default=[])
ap.add_argument('--protocol-commit', default='')
a = ap.parse_args()
P = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z'
CODE = f'{P}/Humanoid_benchmark-bai'
RUN, D = Path(a.run), Path(a.stage) / a.target
shutil.rmtree(D, ignore_errors=True)
inloop = [json.loads(l) for l in open(RUN / 'logs/inloop-mse.jsonl')]
curve = {d['step']: round(d['nmse'], 4) for d in inloop}
split = inloop[-1].get('split')
steps = sorted(int(p.name.split('-')[1]) for p in (RUN / 'checkpoints').glob('step-*'))[-2:]
run = json.load(open(RUN / 'run.json'))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


for step in steps:
    src, dst = RUN / f'checkpoints/step-{step:06d}', D / f'step-{step:06d}'
    dst.mkdir(parents=True)
    for f in ('model.pt', 'config.json'):
        shutil.copy2(src / f, dst / f)
    base = json.load(open(src / 'protocol.json'))
    assert base['files']['model.pt']['sha256'] == sha(dst / 'model.pt')
    cfg = json.load(open(dst / 'config.json'))
    tr, pol = cfg['training'], cfg['policy']['policy']
    # train.py writes layout and aug_seed into config.json training (run.json has them only for preflight-only runs)
    lay = dict(tr.get('layout') or run.get('layout') or {})
    if lay.get('num_workers') is None or lay.get('prefetch') is None:
        # ACT's config.json has no layout block: take the launch arguments, else train.py's argparse defaults
        argv = run.get('argv', [])
        src = subprocess.run(['git', '-c', 'safe.directory=*', '-C', CODE, 'show',
                              f'{cfg["code_commit"]}:evaluation/baselines/train.py'], capture_output=True, text=True,
                             check=True).stdout
        for key, flag in (('num_workers', '--workers'), ('prefetch', '--prefetch')):
            if flag in argv:
                lay[key] = int(argv[argv.index(flag) + 1])
            else:
                m = re.search(rf"add_argument\('{flag}', type=int, default=(\d+)", src)
                assert m, f'no default for {flag} in train.py'
                lay[key] = int(m.group(1))
    aug_seed = tr.get('aug_seed', run.get('aug_seed'))
    base.update({
        'task_dir': a.target.split('/')[0], 'training_data': a.data_text,
        'episodes': len(cfg['dataset']['train_episodes']), 'frames': cfg['dataset']['train_frames'],
        'steps': tr['steps'], 'global_batch': tr['batch_size'], 'per_gpu_batch': tr['batch_size'], 'num_gpus': 1,
        'gradient_accumulation_steps': 1, 'save_steps': steps, 'lr': tr['lr'],
        'lr_schedule': f'{tr.get("schedule", "cosine")} after a {tr.get("warmup")}-step linear warm-up',
        'ema': tr.get('ema'), 'augmentation': 'Humanoid Benchmark online augmentation spec v2 (hb-aug-v2-20261109): 15 visual '
        'effects, one per sample at 1.5x; proprio per-joint bias U(+-2 deg) + N(0, 0.25 deg); no delay, no history drop; '
        'model-native image augmentation off',
        # from the run's contract (G1 44/76 ego_view+chest; H2 tasks differ) -- fix found by the A800 session 2026-11-25
        'state_dim': cfg['contract']['state_dim'], 'action_dim': cfg['contract']['action_dim'],
        'cameras': cfg['contract']['cameras'], 'contract': cfg['contract']['name'], 'image_hw': cfg['image_hw'],
        'task_text': cfg.get('task_text'),
        'inloop_mse': {'task': inloop[-1].get('task'), 'split': split, 'every': 250, 'seed': 1234, 'weights': 'ema',
                       'nmse_at_this_step': curve.get(step), 'curve': curve},
        'seed': tr['seed'],
        'reproducibility': {
            'protocol': 'https://github.com/zuo-kuangji/HumanWAM/blob/bai/hb_training/REPRODUCIBILITY.md',
            'protocol_commit': a.protocol_commit,
            'training_seed': tr['seed'],
            'training_seed_source': 'FLASH-Policy upstream default (42)' if pol == 'flash' else 'hb_baselines DEFAULTS seed 0 (= the published act b512* folders)',
            'training_seed_verified_from_run_files': True,
            'augmentation_random_stream': (f'seeded: numpy default_rng([HB_AUG_SEED={aug_seed}, torch.initial_seed(), worker id])'
                                           if aug_seed is not None else
                                           'not seeded: hb_baselines draws the per-sample augmentation from pid/urandom (only FLASH uses '
                                           'HB_AUG_SEED); the distribution is exactly spec v2, the draws are not bit-reproducible'),
            'inloop_mse_seed': 1234,
            'layout': {'nodes': 1, 'gpus_per_node': 1, 'per_gpu_batch': tr['batch_size'], 'global_batch': tr['batch_size'],
                       'gradient_accumulation': 1, 'num_workers': lay.get('num_workers'), 'prefetch': lay.get('prefetch')},
            'environment': 'hb-baselines (evaluation/baselines/requirements.txt: Python 3.12.1, torch 2.9.0+cu128, torchvision 0.24.0); '
                           'training_records/pip_freeze_hb-baselines.txt',
            'hardware': 'Aliyun PAI DLC, 1 x NVIDIA A800 80 GB',
            'upstream_code': f'github.com/zuo-kuangji/Humanoid_benchmark bai @ {cfg["code_commit"]} (evaluation/baselines/train.py '
                             f'--policy {pol} --contract g1_sonic_dfx6)'
                             + (f'; policy from {tr["upstream"]}' if tr.get('upstream') else ''),
            'determinism': 'statistical reproducibility: same data commit, config, seed and layout give the same curves within '
                           'run-to-run noise; GPU kernels are not bitwise deterministic',
            'exceptions': a.exception,
        },
        'inference': f'Humanoid_benchmark evaluation/policy/{pol.upper()} (evaluation/baselines/adapters.py, runtime.BaselinePolicy) '
                     'loads this folder (config.json + model.pt); training_records/code_* in the last checkpoint is the exact code',
        'resume_state_included': False,
    })
    if step == steps[-1]:
        tdir = dst / 'training_records'
        tdir.mkdir()
        if not (RUN / 'code_commit.txt').is_file():  # 11-25: A800 FLASH runs do not write it; config.json records the commit
            (RUN / 'code_commit.txt').write_text(cfg['code_commit'] + '\n')
        for f in ('run.json', 'train_log.jsonl', 'code_commit.txt'):
            shutil.copy2(RUN / f, tdir / f)
        shutil.copy2(RUN / 'logs/inloop-mse.jsonl', tdir / 'inloop-mse.jsonl')
        shutil.copy2(a.train_log, tdir / 'train.log')
        shutil.copy2(a.launch, tdir / Path(a.launch).name)
        # code snapshot = the run's own commit via git archive, never the checkout's current HEAD (11-25: the NAS
        # checkout moved past 9cca6255 while B6 FLASH was trained at it; the FLASH session caught this)
        commit = cfg['code_commit']
        cdir = tdir / f'code_{commit[:8]}'
        git = ['git', '-c', 'safe.directory=*', '-C', CODE]
        rels = [r for r in ('evaluation/baselines', 'evaluation/augmentation/hb_aug_v2.py', f'evaluation/policy/{pol.upper()}/model.py')
                if subprocess.run(git + ['cat-file', '-e', f'{commit}:{r}'], capture_output=True).returncode == 0]
        assert 'evaluation/baselines' in rels, f'commit {commit} not in {CODE}'
        tar = subprocess.run(git + ['archive', '--format=tar', commit] + rels, capture_output=True, check=True).stdout
        cdir.mkdir()
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            tf.extractall(cdir, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
        env = subprocess.run([f'{P}/policies-20261109/envs/hb-baselines/bin/python', '-m', 'pip', 'freeze'],
                             capture_output=True, text=True).stdout
        (tdir / 'pip_freeze_hb-baselines.txt').write_text(env)
    base['files'] = {str(p.relative_to(dst)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                     for p in sorted(dst.rglob('*')) if p.is_file() and p.name not in ('protocol.json', 'SHA256SUMS')}
    (dst / 'protocol.json').write_text(json.dumps(base, indent=1))
    (dst / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(dst)}\n' for p in sorted(dst.rglob('*'))
                                            if p.is_file() and p.name != 'SHA256SUMS'))
    print(step, len(base['files']), 'files; nMSE', curve.get(step), split)
