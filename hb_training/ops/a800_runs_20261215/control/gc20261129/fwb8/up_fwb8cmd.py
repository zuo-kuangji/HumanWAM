"""2026-11-30 user (plan B): FastWAM A23 / B8 continued 4000 steps from fastwam/b8-table-wipe/b512-cont2k/step-006000 on
COMMANDED hands (data/b8cmd) -> HF fastwam b8-table-wipe/b512-cont2k-cmd-cont4k/step-008000, step-009000, step-010000
(total steps; this run's 2000 / 3000 / 4000; its 1000 = total 7000 is not published). Same collector and file set as the
cont2k upload of the auto-upload daemon (hb_autoupload.py, imported); protocol.json of every step carries global_step
(the cumulative step) and run_step. Usage (master-0): cd $P/hf-sidecar-tools-20261110 && $G/envs/psi0/bin/python up_fwb8cmd.py [--dry]
Gateway in-process (HF, *.hf.co and the HF S3 LFS host -> 10.93.0.90), no Xet."""
import os, socket, sys
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))) else _o(h, *a, **k)
socket.getaddrinfo = gw
sys.path.insert(0, '/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/hf-sidecar-tools-20261110')
import json, time
from pathlib import Path
import hb_autoupload as H

DRY = '--dry' in sys.argv
T, B = 'b8cmd-cont4k', 'b8-cont2k'
for d in (H.TASKDIR, H.DESC, H.TASKNAME, H.HFDATA, H.ROBOT, H.EPISODES_OF):
    if B in d:
        d.setdefault(T, d[B])
H.SUBDIR[('fastwam', T)] = 'b512-cont2k-cmd-cont4k'
R = H.FW / 'runs' / T
link = H.FW / 'data' / T  # data/<run name> -> b8cmd (made by fastwam_cont_b8cmd.sh rank 0)
if not link.exists():
    os.symlink('b8cmd', link)
done = json.loads((R / 'complete.json').read_text())
assert done['continued_from_step'] == 6000 and done['max_steps'] == 4000 and done['save_every'] == 1000, done
c = H._collect_fastwam_v1(T)
assert c is not None
W = R / 'out' / 'checkpoints' / 'weights'
c['eps'] = [dict(epoch=None, step=6000 + s, run_step=s, name=f'step-{6000 + s:06d}', files={'model.pt': W / f'step_{s:06d}.pt'})
            for s in (2000, 3000, 4000)]
for e in c['eps']:
    assert e['files']['model.pt'].is_file(), e
base_dir = f"fastwam/{H.TASKDIR[B]}/{H.SUBDIR[('fastwam', B)]}/step-006000"
c['proto'].update(
    total_steps=10000, save_steps=[8000, 9000, 10000], continuation_steps=4000, continued_from=base_dir,
    continuation=("weights only (DiT + proprio encoder loaded before DeepSpeed init, code/hb_fastwam_cont.py): fresh AdamW, "
                  "warmup 5 % (200 steps) to peak lr 3e-5 (0.3 x the original 1e-4), cosine to 1 % over 4000 steps; batch "
                  "4 nodes x 8 x 16 = 512, no accumulation, seed 42; checkpoints every 1000 of this run, published 2000 / 3000 "
                  "/ 4000 = total 8000 / 9000 / 10000 (user 2026-11-30: ~60 % / ~80 % / last, rounded to 1000)"),
    hands=("COMMANDED hands: action[64:76] = teleop.inspire_left_hand_cmd + teleop.inspire_right_hand_cmd (hb_baselines "
           "contract g1_sonic_cmd, rule 2026-11-27); the source run (b512-cont2k, total 6000) learned the measured Inspire "
           "state there. Data: fastwam/data/b8cmd (code/hb_fastwam_convert_cmd.py), otherwise identical to the earlier runs; "
           "state44 keeps the measured hands"),
    in_training_mse="eval-action-mse key b8c (layout g1cmd: commanded-hand ground truth), every 250 steps",
    owner_decision=("2026-11-30 user (plan B): FastWAM A23 continued 4000 steps at once on the commanded hands "
                    "(「FastWAM 的指令手数据还没做出来。现在先做，做完再开训」); exceptions registered by hb训练部署: "
                    "continuation steps 4000, hands switched from measured to commanded, data not 3-factor trimmed"),
    best_checkpoint="none this time: choose between step-009000 and step-010000 by the in-training MSE",
    early_stop="not applied (fixed 4000 steps)")
c['common']['code/fastwam_cont_b8cmd.sh'] = H.G / 'hb_fastwam' / 'fastwam_cont_b8cmd.sh'
c['common']['dataset_meta/hb_cmd_hands_check.json'] = H.FW / 'data' / 'b8cmd' / 'meta' / 'hb_cmd_hands_check.json'
c['common']['dataset_meta/README_hb_cmd_hands.md'] = H.FW / 'data' / 'b8cmd' / 'meta' / 'README_hb_cmd_hands.md'
mse = R / 'out' / 'inloop-mse.jsonl'
for cand in (mse, R / 'logs' / 'inloop-mse.jsonl'):
    if cand.is_file():
        c['common']['inloop-mse.jsonl'] = cand
        break
for k, v in c['common'].items():
    assert Path(v).is_file(), (k, v)
dst = H.stage('fastwam', T, c)
for e in c['eps']:
    pp = dst / e['name'] / 'protocol.json'
    pr = json.loads(pp.read_text())
    pr['global_step'] = e['step']; pr['run_step'] = e['run_step']
    pp.write_text(json.dumps(pr, indent=2, ensure_ascii=False, default=str) + '\n')
files = sorted(str(p.relative_to(dst)) for p in dst.rglob('*') if p.is_file())
print('STAGED', dst, len(files), 'files; HF path', H.repo_path('fastwam', T), flush=True)
for e in c['eps']:
    print(' ', e['name'], json.loads((dst / e['name'] / 'protocol.json').read_text())['global_step'], 'run_step', e['run_step'], flush=True)
ref = H.api.list_repo_files('humanoid-benchmark/fastwam')
pre = f"{H.TASKDIR[B]}/{H.SUBDIR[('fastwam', B)]}/step-006000/"
rs = sorted(f[len(pre):] for f in ref if f.startswith(pre))
ls = sorted(f.split('/', 1)[1] for f in files if f.startswith('step-010000/'))
print('cont2k step-006000 on HF:', len(rs), '| staged step-010000:', len(ls), '| only HF', sorted(set(rs) - set(ls)), '| only staged', sorted(set(ls) - set(rs)), flush=True)
if any(f.startswith(H.repo_path('fastwam', T) + '/') for f in ref):
    print('ALREADY ON HF', H.repo_path('fastwam', T)); sys.exit(2)
if DRY:
    sys.exit(0)
res = H.upload('fastwam', T, dst)
ok = not res['bad'] and not res['extra'] and not res['private']
out = dict(status='uploaded' if ok else 'mismatch', utc=time.strftime('%FT%TZ', time.gmtime()), path=H.repo_path('fastwam', T), **res)
(H.A / 'manual').mkdir(exist_ok=True)
(H.A / 'manual' / f'fastwam-{T}.json').write_text(json.dumps(out, indent=1) + '\n')
print('RESULT', json.dumps(out)[:800], flush=True)
sys.exit(0 if ok else 1)
