"""flash_a800_publish.py TASK [--dry] (2026-11-25): publish one finished A800 FLASH run to the public HF repo
humanoid-benchmark/flash with the collaborator's tools (hb_baselines/1 format, last two checkpoints, no resume state):
stage_hb_baselines_a800.py -> README (current Hub README + one table row + one section) -> upload_model_hf.py (one
commit, refuses an existing folder, verifies every file). Gateway in-process only; token from /root/.hb-secrets/hf_token
(master-0 local disk), passed on stdin, never printed. --dry stages and writes the README locally without uploading."""
import json, os, socket, subprocess, sys, time
from pathlib import Path

task, dry = sys.argv[1], '--dry' in sys.argv
G = '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109'
P = os.path.dirname(G); TOOLS = f'{P}/hf-tools-hb-baselines-20261125'; GW = '10.93.0.90'
RUN = Path(os.environ.get('HB_PUB_RUN', f'{P}/flash-runs/{task}-b512-s12000'))
STAGE = Path(f'{P}/hf-stage-flash-a800/{task}')
TGT = {'a3v4p': 'a3-fridge-open-v4/b512-trim3f', 'a7v4p': 'a7-cabinet-close-v4/b512-trim3f', 'b1v2p': 'b1-riceball-microwave/b512-trim3f', 'a14cr5': 'a14-unscrew-bulb/b512-trim3f', 'a17cr4': 'a17-unscrew-bottle/b512-trim3f', 'a18cr4': 'a18-pour-water/b512-trim3f', 'a3v4': 'a3-fridge-open-v4/b512', 'a7v4': 'a7-cabinet-close-v4/b512', 'a10v3': 'a10-trolley-push-v3/b512',
       'basketv2': 'a20-basket-transfer/b512-trimv2-pure', 'b1': 'b1-riceball-microwave/b512', 'b5': 'b5-chair-push/b512',
       'b5ss': 'b5-chair-push-standing-start/b512', 'b8': 'b8-table-wipe/b512', 'c6': 'c6-bathroom-door-fetch/b512',
       'a9': 'a9-pedal-open/b512', 'a17cr2': 'a17-unscrew-bottle/b512-2cam-cropped-v2',
       'a18cr2': 'a18-pour-water/b512-2cam-cropped-v2', 'a14cr3': 'a14-unscrew-bulb/cropped-v3-b512',
       'b6v6': 'b6-pedal-bin/TEST-ONLY', 'b1v2': 'b1-riceball-microwave/b512-v2', 'b4': 'b4-cushion/b512', 'a29': 'a29-drawer-close/b512', 'a21': 'a21-floor-basket-transfer/b512'}
LABEL = {'a3v4p': 'A3 fridge open (v4, A29 three-frame trim)', 'a7v4p': 'A7 cabinet close (v4, A29 three-frame trim)', 'b1v2p': 'B1 rice ball into the microwave (v2, A29 three-frame trim)', 'a14cr5': 'A14 screw bulb (cropped v5, three-frame trim, planner interface)', 'a17cr4': 'A17 unscrew bottle (cropped v4, three-frame trim)', 'a18cr4': 'A18 pour water (cropped v4, three-frame trim)', 'a3v4': 'A3 fridge open (v4)', 'a7v4': 'A7 cabinet close (v4)', 'a10v3': 'A10 trolley push (v3)',
         'basketv2': 'A20 basket transfer (pre-reach trimmed, v2)', 'b1': 'B1 rice ball into the microwave',
         'b5': 'B5 chair push', 'b5ss': 'B5 chair push, standing start (A22)', 'b8': 'B8 table wipe',
         'c6': 'C6 bathroom door fetch (long task)', 'a9': 'A9 pedal open', 'a17cr2': 'A17 unscrew bottle (cropped v2)',
         'a18cr2': 'A18 pour water (cropped v2)', 'a14cr3': 'A14 screw bulb (cropped v3, planner interface)', 'b6v6': 'B6 test', 'b1v2': 'B1 rice ball into the microwave, data v2', 'b4': 'B4 cushion from bed to sofa', 'a29': 'A29 drawer close (black-marble kitchen, 30 Hz)', 'a21': 'A21 floor basket transfer (idle-trimmed)'}
DATA = {'a3v4p': ('a3-fridge-open-expert-v4', 'fe89f5b3'), 'a7v4p': ('a7-cabinet-close-expert-v4', 'd3ec8057'), 'b1v2p': ('b1-riceball-microwave-expert-v2-30hz', '276ceb91'), 'a14cr5': ('a14-screw-bulb', '33beae7c'), 'a17cr4': ('a17-unscrew-bottle', 'f7105314'), 'a18cr4': ('a18-pour-water', '73fd5225'), 'a3v4': ('a3-fridge-open-v4', '6393d4a'), 'a7v4': ('a7-cabinet-close-v4', '90cc2b5'),
        'a10v3': ('a10-trolley-push-v3', '6e410c5'), 'basketv2': ('a20-basket-transfer-pre-reach-trim-expert-v2', 'c4df4d4'),
        'b1': ('b1-riceball-microwave-expert-v1', '36da298'), 'b5': ('b5-chair-push-expert-v1', 'b85b7e9'),
        'b5ss': ('A22-chair-push-standing-start-expert-v1-formerly-b5', '913f5a1'), 'b8': ('b8-table-wipe-expert-v1', '3b2e618'),
        'c6': ('c6-bathroom-door-fetch-expert-v1', '3afba69'), 'a9': ('a9-pedal-open-expert-v1', '8d43206'),
        'a17cr2': ('a17-unscrew-bottle', '3520b70f'), 'a18cr2': ('a18-pour-water', '44cdd571'),
        'a14cr3': ('a14-screw-bulb', '79fe08a'), 'b6v6': ('b6-pedal-bin', 'ad2f5bf'), 'b1v2': ('b1-riceball-microwave-expert-v2-30hz', 'b58f0434'), 'b4': ('b4-cushion', '194e7cde'), 'a29': ('a29-drawer-close-black-marble-30hz-v1', 'd03c19e6'), 'a21': ('a21-floor-transfer-basket-trim-raw-head-expert-v1', '682f2bfc')}
target = TGT[task]
_orig = socket.getaddrinfo
def _gw(host, *a, **k):
    h = host.decode() if isinstance(host, bytes) else host
    if h and (h == 'huggingface.co' or h.endswith('.huggingface.co') or h.endswith('.hf.co')):
        return _orig(GW, *a, **k)
    return _orig(host, *a, **k)
socket.getaddrinfo = _gw
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'

def protocol_commit():
    for d in (f'{P}/HumanWAM-bai', f'{G}/HumanWAM'):
        try:
            return subprocess.run(['git', '-C', d, 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            pass
    return ''

# 1) stage
pc = protocol_commit()
cmd = [f'{G}/envs/hb-baselines/bin/python', '-I', f'{G}/hb_flash/stage_hb_baselines_a800.py', str(RUN), str(STAGE), target,
       os.environ.get('HB_PUB_LOG', str(RUN / 'logs/train-a800.log')), os.environ.get('HB_PUB_LAUNCHER', f'{G}/hb_flash/flash_pool_a800.sh'),
       f'{DATA[task][0]} @{DATA[task][1]}, all episodes (' + os.environ.get('HB_PUB_NOTE', 'A800 FLASH pool 2026-11-25') + ')', '--protocol-commit', pc]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip()[-2000:], flush=True)
if r.returncode:
    sys.exit(f'stage failed rc {r.returncode}')
steps = sorted(int(p.name.split('-')[1]) for p in (STAGE / target).glob('step-*'))
cfg = json.load(open(STAGE / target / f'step-{steps[-1]:06d}/config.json'))
inl = [json.loads(l) for l in open(RUN / 'logs/inloop-mse.jsonl')]
curve = {d['step']: d['nmse'] for d in inl}; split = inl[-1].get('split')
best = min(steps, key=lambda s: curve.get(s, 9e9))
con = cfg['contract']; ds = cfg['dataset']; tr = cfg['training']
neps, frames = len(ds['train_episodes']), ds['train_frames']
robot = 'Unitree G1 (Inspire hands)' if con.get('robot') == 'g1' else 'Unitree H2 (Sharpa hands)'
cams = ', '.join(con['cameras']); date = time.strftime('%Y-%m-%d', time.gmtime())
dtext = f'`{DATA[task][0]}` @{DATA[task][1]}, all {neps} episodes ({frames:,} frames)'
ck = ', '.join(f'`step-{s:06d}`' for s in steps)
row = f'| `{target}/` | {LABEL[task]} | {robot} | {cams} | {dtext} | {tr["batch_size"]} | {tr["steps"]:,} | {ck} | `step-{best:06d}` |'
want = [s for s in (250, 2000, 4000, 6000, 8000, 10000, 12000) if s in curve]
low = min(curve, key=curve.get)
cells = [f'{curve[s]:.4f}' + (' (lowest)' if s == low else '') for s in want]
if split == 'train10':
    where = 'on 10 equally spaced training episodes (every episode is used for training; there are no held-out episodes)'
else:
    where = f'on the `{split}` split'
sec = [f'## {LABEL[task]}, batch {tr["batch_size"]}, steps {steps[0]} and {steps[-1]} ({date})', '',
       f'Checkpoints: [`{target}/step-{best:06d}/`]({target}/step-{best:06d}) (evaluated) and '
       + ' and '.join(f'[`step-{s:06d}/`]({target}/step-{s:06d})' for s in steps if s != best) + '.', '',
       '**Data.**', f'- Source: `{DATA[task][0]}` @{DATA[task][1]}.', f'- All {neps} episodes ({frames:,} frames) are used for training.']
if cfg.get('task_text'):
    sec.append(f'- Instruction: "{cfg["task_text"]}"')
sec.append(f'- Humanoid_benchmark commit: {cfg["code_commit"][:8]}.')
if con.get('robot') != 'g1':
    sk = ', '.join(f'{k} {b - a}' for k, a, b in con['state']); ak = ', '.join(f'{k} {b - a}' for k, a, b in con['action'])
    sec += ['', f'**Robot and interface ({con["name"]}).** {robot}. This replaces the G1 inputs and outputs described under Recipe;',
            'the model, FLASH settings, training and augmentation are the same.',
            f'- State, {con["state_dim"]}-D: {sk}. No joint velocities.', f'- Action, {con["action_dim"]}-D: {ak}.',
            f'- Cameras (model input): {cams}.']
sec += ['', f'**Training hardware.** One NVIDIA A800 80 GB (Aliyun PAI DLC), batch {tr["batch_size"]}, no gradient accumulation, seed {tr["seed"]}.', '',
        f'**In-training normalized action MSE {where}.**', '',
        '| Step | ' + ' | '.join(f'{s:,}' for s in want) + ' |', '|---|' + '---|' * len(want), '| MSE | ' + ' | '.join(cells) + ' |', '',
        'Closed-loop evaluation: pending.']
# 2) README = current Hub README + row + section
from huggingface_hub import hf_hub_download
tok = open('/root/.hb-secrets/hf_token').read().strip()
cur = open(hf_hub_download('humanoid-benchmark/flash', 'README.md', token=tok, cache_dir='/dev/shm/hf_flash_readme',
                           force_download=True)).read()
assert f'`{target}/`' not in cur, f'{target} already in README'
lines = cur.rstrip('\n').split('\n')
h = next(i for i, l in enumerate(lines) if l.strip() == '## Checkpoints')
t0 = next(i for i in range(h + 1, len(lines)) if lines[i].startswith('|'))
t1 = t0
while t1 + 1 < len(lines) and lines[t1 + 1].startswith('|'):
    t1 += 1
assert lines[t0].count('|') == row.count('|'), f'Checkpoints table has {lines[t0].count("|") - 1} columns, row has {row.count("|") - 1}'
lines.insert(t1 + 1, row)
new = '\n'.join(lines) + '\n\n' + '\n'.join(sec) + '\n'
(STAGE / 'README.md').write_text(new)
print('README +%d lines; evaluated step-%06d nMSE %.4f; split %s' % (len(sec) + 1, best, curve.get(best, -1), split), flush=True)
if dry:
    print('DRY: not uploading'); sys.exit(0)
# 3) upload (one commit, refuses an existing folder, verifies)
env = dict(os.environ, HB_GATEWAY_IP=GW, HF_HUB_DISABLE_XET='1')
u = subprocess.run([sys.executable, f'{TOOLS}/upload_model_hf.py', 'flash', str(STAGE), target,
                    f'FLASH {LABEL[task]}: A800 1 GPU x 512, 12000 steps, {ck}'], input=tok + '\n', capture_output=True, text=True, env=env)
print(u.stdout.strip()[-3000:], u.stderr.strip()[-2000:], flush=True)
ok = u.returncode == 0 and 'VERIFIED_OK' in u.stdout
sys.exit(0 if ok else 3)
