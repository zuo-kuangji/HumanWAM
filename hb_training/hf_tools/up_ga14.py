"""2026-11-29: GR00T A14 on the pause-trim data (a14cr5, a14-screw-bulb @33beae7c, 3-frame stationary trim), trained
2026-11-28 on A800 (11000 steps by the 11-28 step rule, saves 8800 + 11000, 4 x 8 x 16 fallback layout) but never
uploaded: the auto-upload expected the 3200 / 4000 saves and gave up after 5 tries. Same collector and file set as
groot2x32 H2 (hb_autoupload.py, imported), with the run's own save list -> HF groot a14-unscrew-bulb/b512-trim3f/.
protocol.json of every step: global_step (= run_step, a run from the base model).
Usage (master-0): cd $P/hf-sidecar-tools-20261110 && $G/envs/psi0/bin/python up_ga14.py $P [--dry]"""
import os, socket, sys
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))) else _o(h, *a, **k)
socket.getaddrinfo = gw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time
import hb_autoupload as H

DRY = '--dry' in sys.argv
T = 'a14cr5'
run = H.G / 'groot-runs-2x32' / T
plan = H.rd(run / 'production-complete.json')
want = plan['save_list']
assert want == [8800, 11000] and plan['max_steps'] == 11000, plan
c = H._collect_groot2x32_before_h2(T)
c['eps'] = [e for e in c['eps'] if e['step'] in want]
assert [e['step'] for e in c['eps']] == want, [e['step'] for e in c['eps']]
for e in c['eps']:
    assert e['files'], e
hist = [h for h in H.rd(run / f'production/checkpoint-{want[-1]}/trainer_state.json')['log_history'] if 'loss' in h]
curve = run / 'loss_curve.csv'
curve.write_text('step,loss,learning_rate,grad_norm\n' + ''.join(
    f"{h['step']},{h['loss']},{h.get('learning_rate', '')},{h.get('grad_norm', '')}\n" for h in hist))
last = [h['loss'] for h in hist[-50:]]
c['common']['loss_curve.csv'] = curve
c['proto'].update(
    cameras=['observation.images.head', 'observation.images.chest'],
    training_data=H.H2DATA[T], episodes=100, split='all 100 episodes for training',
    state_layout='state78 = observation.state (75: legs 0-11, waist 12-14, left arm 15-21, right arm 22-28, '
                 'head 29-30, hands 31-74) + observation.projected_gravity (3); no joint velocity',
    action_layout=H.H2ACTION[T],
    initialization='GR00T N1.7 base (groot-n17-base); VLM nvidia/Cosmos-Reason2-2B',
    recipe_reference=(f'{H.H2REF[T]} recipe with cameras head + chest and global batch 512 (4 nodes x 8 GPUs x 16 per GPU, '
                      'no gradient accumulation: the fallback layout recorded in production-complete.json); 11000 steps = '
                      'ceil to 1000 of 4000 x 1377.1 frames per episode / 544.33 (step rule 2026-11-28); saves 8800 (80 %) + 11000'),
    published_steps=want, final_loss_mean_last50=round(sum(last) / len(last), 5), loss_curve='loss_curve.csv',
    early_stop='not applied (trained 2026-11-28, before the early-stop rule of 2026-11-29)',
    upload_note='uploaded 2026-11-29 by up_ga14.py: the auto-upload expected the 3200 / 4000 saves of the 4000-step rule')
dst = H.stage('groot2x32', T, c)
for e in c['eps']:
    pp = dst / e['name'] / 'protocol.json'
    pr = json.loads(pp.read_text())
    assert pr['global_step'] == e['step']
    pr['run_step'] = e['step']
    pp.write_text(json.dumps(pr, indent=2, ensure_ascii=False, default=str) + '\n')
path = H.repo_path('groot2x32', T)
files = sorted(str(p.relative_to(dst)) for p in dst.rglob('*') if p.is_file())
print('STAGED', dst, len(files), 'files; HF path', path)
ref = H.api.list_repo_files('humanoid-benchmark/groot')
pre = 'a17-unscrew-bottle/b512-trim3f/step-004000/'
rs = sorted(f[len(pre):] for f in ref if f.startswith(pre))
ls = sorted(f.split('/', 1)[1] for f in files if f.startswith('step-011000/'))
print('ref a17 b512-trim3f step-004000:', len(rs), '| staged step-011000:', len(ls))
print('  only ref   :', sorted(set(rs) - set(ls)))
print('  only staged:', sorted(set(ls) - set(rs)))
if any(f.startswith(path + '/') for f in ref):
    print('ALREADY ON HF', path); sys.exit(2)
if DRY:
    sys.exit(0)
res = H.upload('groot2x32', T, dst)
ok = not res['bad'] and not res['extra'] and not res['private']
out = dict(status='uploaded' if ok else 'mismatch', utc=time.strftime('%FT%TZ', time.gmtime()), path=path, **res)
(H.A / 'manual').mkdir(exist_ok=True)
(H.A / 'manual' / f'groot2x32-{T}.json').write_text(json.dumps(out, indent=1) + '\n')
print('RESULT', json.dumps(out)[:800])
