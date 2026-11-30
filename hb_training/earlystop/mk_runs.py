import json, re, sys
# 2026-11-29 early-stop rule per model (HumanWAM main 36b7b24): GR00T / Psi-Zero (in-training MSE of the raw weights)
# patience 6 and the warm-up evaluations excluded; owner 11-29 (HumanWAM main 1036efd): EMA models too (FLASH, FM-DiT warm-up 500)
P = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z'
G = P + '/policies-20261109'
runs = []
for name, wu in (('a17cr4-cont16k', 800), ('a18cr4-cont8k-cont8k', 400)):  # warm-up 5 % of 16000 / 8000
    root = f'{G}/groot-runs-cont/{name}'
    runs.append(dict(name=f'groot-{name}', model='GR00T', root=root, jsonl='logs/inloop-mse.jsonl',
                     ckpt_glob='production/checkpoint-*', ckpt_step_re=r'checkpoint-(\d+)$',
                     done_markers=['production-complete.json', 'logs/exit-node-0'], write_markers=[],
                     patience=6, warmup_steps=wu,
                     kill_regex=r'hb_launch\.py.*' + root + '/production'))
small = [('fm_b8', 'fmdit-runs/b8-fm_dit-b512-cont60k'), ('fm_basketv2', 'fmdit-runs/basketv2-fm_dit-b512-cont46k'),
         ('fm_a10v3', 'fmdit-runs/a10v3-fm_dit-b512-cont87k'), ('fm_b6v7', 'fmdit-runs/b6v7-fm_dit-b512-cont52k'),
         ('fm_b7gv3', 'fmdit-runs/b7gv3-fm_dit-b512-s81000'), ('flash_a17f0', 'flash-runs/a17cr4-b512-f0-s30000'),
         ('flash_a18f0', 'flash-runs/a18cr4-b512-f0-s30000'), ('flash_b8f0', 'flash-runs/b8-b512-f0-s30000')]
for job, rel in small:
    root = f'{P}/{rel}'
    runs.append(dict(name=job, model=job.split('_')[0], root=root, jsonl='logs/inloop-mse.jsonl',
                     ckpt_glob='checkpoints/step-*', ckpt_step_re=r'step-(\d+)$',
                     done_markers=['A800_DONE'], write_markers=['A800_DONE'], patience=6, warmup_steps=500,
                     kill_regex=r'baselines/train\.py .*--out ' + root + r'( |$)'))
# Psi-Zero A22 (b5c) continuation: project dir <ROOT>/train/finetune/<run>/ (inloop-mse.jsonl, checkpoints/ckpt_N); warm-up 400
root = f'{G}/psi0-runs/b5c/cont8k'
runs.append(dict(name='psi0-b5c-cont8k', model='Psi-Zero', root=root, jsonl='train/finetune/*/inloop-mse.jsonl',
                 ckpt_glob='train/finetune/*/checkpoints/ckpt_*', ckpt_step_re=r'ckpt_(\d+)$',
                 done_markers=['production-complete.json', 'logs/prod-node-0.exit'], write_markers=[],
                 patience=6, warmup_steps=400, kill_regex=r'hb_train\.py.*' + root + '/train'))
# Psi-Zero A15 v3 from base (control/gc20261129/y01_psi0_a15.sh, 2026-11-30): <ROOT>/train/finetune/<run>/; warm-up 550 (2.5 % of 22000)
root = f'{G}/psi0-runs/a15v3/b512'
runs.append(dict(name='psi0-a15v3-b512', model='Psi-Zero', root=root, jsonl='train/finetune/*/inloop-mse.jsonl',
                 ckpt_glob='train/finetune/*/checkpoints/ckpt_*', ckpt_step_re=r'ckpt_(\d+)$',
                 done_markers=['production-complete.json', 'logs/prod-node-0.exit'], write_markers=[],
                 patience=6, warmup_steps=550, kill_regex=r'hb_train\.py.*' + root + '/train'))
# 2026-11-30 queue tail (control/gc20261129/tail_big_20261130.sh): GR00T A15 v3 22000 (warm-up 1100), GR00T C6 v2 77000
# (warm-up 3850), Psi-Zero C6 v2 77000 (warm-up 1925 = 2.5 %)
for name, wu in (('a15v3', 1100), ('c6v2', 3850)):
    root = f'{G}/groot-runs-2x32/{name}'
    runs.append(dict(name=f'groot-{name}-b512', model='GR00T', root=root, jsonl='logs/inloop-mse.jsonl',
                     ckpt_glob='production/checkpoint-*', ckpt_step_re=r'checkpoint-(\d+)$',
                     done_markers=['production-complete.json', 'logs/exit-node-0'], write_markers=[],
                     patience=6, warmup_steps=wu, best_dir='production/best', kill_regex=r'hb_launch\.py.*' + root + '/production'))
root = f'{G}/psi0-runs/c6v2/b512'
runs.append(dict(name='psi0-c6v2-b512', model='Psi-Zero', root=root, jsonl='train/finetune/*/inloop-mse.jsonl',
                 ckpt_glob='train/finetune/*/checkpoints/ckpt_*', ckpt_step_re=r'ckpt_(\d+)$',
                 done_markers=['production-complete.json', 'logs/prod-node-0.exit'], write_markers=[],
                 patience=6, warmup_steps=1925, best_dir='best', kill_regex=r'hb_train\.py.*' + root + '/train'))
json.dump(runs, open(sys.argv[1], 'w'), indent=1)
print(len(runs), 'runs', [(r['name'], r['patience'], r['warmup_steps']) for r in runs])
