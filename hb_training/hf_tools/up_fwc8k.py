"""2026-11-29: FastWAM A17 (cr2 data) continued 8000 steps from fastwam/a17-unscrew-bottle/b512-cont2k/step-006000 (total
14000) -> HF fastwam a17-unscrew-bottle/b512-cont8k/step-012400 and step-014000, same file set and code path as the
cont2k upload of the auto-upload daemon (hb_autoupload.py, imported); protocol.json of every step carries global_step
(the cumulative step) and run_step (the step of this run).
Usage (master-0): cd $P/hf-sidecar-tools-20261110 && $G/envs/psi0/bin/python up_fwc8k.py $P [--dry]
Gateway in-process (HF, *.hf.co and the HF S3 LFS host -> 10.93.0.90), no Xet."""
import os, socket, sys
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co') or (hh.startswith('hf-hub-lfs') and hh.endswith('.amazonaws.com'))) else _o(h, *a, **k)
socket.getaddrinfo = gw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time
from pathlib import Path
import hb_autoupload as H

DRY = '--dry' in sys.argv
T, B = 'a17cr2-cont8k', 'a17cr2-cont2k'
for d in (H.TASKDIR, H.DESC, H.TASKNAME, H.HFDATA, H.ROBOT, H.EPISODES_OF):
    if B in d:
        d.setdefault(T, d[B])
H.SUBDIR[('fastwam', T)] = 'b512-cont8k'
R = H.FW / 'runs' / T
link = H.FW / 'data' / T  # the cont2k convention: data/<task>-cont2k -> <task>; collect reads data/<run name>
if not link.exists():
    os.symlink('a17cr2', link)
done = json.loads((R / 'complete.json').read_text())
assert done['continued_from_step'] == 6000 and done['max_steps'] == 8000 and done['save_every'] == 6400, done
c = H._collect_fastwam_v1(T)
assert c is not None
for e in c['eps']:
    e['run_step'] = e['step']; e['step'] += 6000; e['name'] = f"step-{e['step']:06d}"
assert [e['name'] for e in c['eps']] == ['step-012400', 'step-014000'], [e['name'] for e in c['eps']]
base_dir = f"fastwam/{H.TASKDIR[B]}/{H.SUBDIR[('fastwam', B)]}/step-006000"
c['proto'].update(total_steps=14000, save_steps=[12400, 14000], continuation_steps=8000, continued_from=base_dir,
                  continuation=("weights only (DiT + proprio encoder loaded before DeepSpeed init, code/hb_fastwam_cont.py): "
                                "fresh AdamW, warmup 5 % to peak lr 1e-4 (the from-scratch peak, owner 2026-11-28), cosine to "
                                "1 % over 8000 steps; same data, normalization, augmentation, batch (4 nodes x 8 x 16 = 512) and "
                                "seed 42 as the earlier runs; checkpoints 6400 / 8000 of this run = total 12400 / 14000"),
                  owner_decision=("2026-11-28 user: FastWAM和Psi-Zero在A17上成功率太低了，得安排续训，和GR00T一样，各续训8000个步看看 "
                                  "(peak lr = the from-scratch peak, HumanWAM main protocol exceptions)"),
                  early_stop="not applied to this FastWAM run (agreed 2026-11-29: trains to the end)")
c['common']['code/fw_a17cr2_cont8k.sh'] = H.G / 'hb_fastwam' / 'fw_a17cr2_cont8k.sh'
c['common']['code/fastwam_cont_r80.sh'] = H.G / 'hb_fastwam' / 'fastwam_cont_r80.sh'
for k, v in c['common'].items():
    assert Path(v).is_file(), (k, v)
dst = H.stage('fastwam', T, c)
for e in c['eps']:
    pp = dst / e['name'] / 'protocol.json'
    pr = json.loads(pp.read_text())
    assert pr['global_step'] == e['step'], (pr['global_step'], e['step'])
    pr['run_step'] = e['run_step']
    pp.write_text(json.dumps(pr, indent=2, ensure_ascii=False, default=str) + '\n')
files = sorted(str(p.relative_to(dst)) for p in dst.rglob('*') if p.is_file())
print('STAGED', dst, len(files), 'files; HF path', H.repo_path('fastwam', T))
for e in c['eps']:
    print(' ', e['name'], json.loads((dst / e['name'] / 'protocol.json').read_text())['global_step'], 'run_step', e['run_step'])
# compare with the cont2k file set on HF
ref = H.api.list_repo_files('humanoid-benchmark/fastwam')
pre = f"{H.TASKDIR[B]}/{H.SUBDIR[('fastwam', B)]}/step-006000/"
rs = sorted(f[len(pre):] for f in ref if f.startswith(pre))
ls = sorted(f.split('/', 1)[1] for f in files if f.startswith('step-014000/'))
print('cont2k step-006000 on HF:', len(rs), '| staged step-014000:', len(ls))
print('  only on HF :', sorted(set(rs) - set(ls)))
print('  only staged:', sorted(set(ls) - set(rs)))
if any(f.startswith(H.repo_path('fastwam', T) + '/') for f in ref):
    print('ALREADY ON HF', H.repo_path('fastwam', T)); sys.exit(2)
if DRY:
    sys.exit(0)
res = H.upload('fastwam', T, dst)
ok = not res['bad'] and not res['extra'] and not res['private']
out = dict(status='uploaded' if ok else 'mismatch', utc=time.strftime('%FT%TZ', time.gmtime()), path=H.repo_path('fastwam', T), **res)
(H.A / 'manual').mkdir(exist_ok=True)
(H.A / 'manual' / f'fastwam-{T}.json').write_text(json.dumps(out, indent=1) + '\n')
print('RESULT', json.dumps(out)[:800])
