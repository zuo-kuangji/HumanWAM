"""2026-11-17 18:2x: the 32 A800 idle after the 9 FM-DiT 30k continuations; continue each to 60k total
(4k collaborator + 30k + 26k), lr 9e-6 (0.3 x the 3e-5 continuation peak), warmup 1300 (5 %), save 13000/26000.
Patches fmdit_upload.py so a continuation of our own uploaded run goes to the same HF folder with steps counted on."""
import json
import sys
from pathlib import Path
G = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109')
F = G / 'fmdit'
mode = sys.argv[1]
if mode == 'jobs':
    lines = {l.split()[0]: l.split() for l in (F / 'jobs.txt').read_text().splitlines() if l.strip() and not l.startswith('#')}
    out = ['# 2026-11-17 18:2x A800 idle: continue the 9 FM-DiT 30k runs another 26000 steps (60k total), lr 9e-6']
    for r in ['a20', 'a10_b512_s3000', 'a3_b512', 'a7_b512_m0', 'a17_b512_m0', 'a18_b512', 'b7_b512', 'b6_b512',
              'b5_b512-cont-20261117']:
        base = lines[r.replace('_m0', '')]
        ck = F / 'runs' / r / 'checkpoints' / 'step-030000'
        cfg = json.loads((ck / 'config.json').read_text())
        assert cfg['contract']['name'] == base[2], (r, cfg['contract']['name'], base[2])
        assert (ck / '.hf_uploaded').exists(), r
        a, b = map(int, base[3].split(':'))
        assert cfg['dataset']['train_episodes'] == list(range(a, b)), r
        jid = f'{r}_x56k'
        assert not (F / 'claims' / jid).exists() and jid not in lines, jid
        out.append(' '.join([jid, base[1], base[2], base[3], str(ck), '26000', '9e-6', '1300', '13000', '28']))
        print(jid, cfg['contract']['name'], base[3], (ck / '.hf_uploaded').read_text().strip())
    with open(F / 'jobs.txt', 'a') as f:
        f.write('\n'.join(out) + '\n')
    print('appended', len(out) - 1)
elif mode == 'patch':
    p = G / 'hb_fmdit/fmdit_upload.py'
    s = p.read_text()
    old = """            if not str(src).startswith(str(F / 'hf')):
                log('SKIP_NO_INIT', ck)
                continue
            rel = src.relative_to(F / 'hf')  # <task dir>/<variant>/step-XXXXXX
            if any(p.endswith('-cont') for p in rel.parts):  # a continuation of our own -cont upload: never published
                log('SKIP_CONT_OF_CONT', ck)
                continue
            dst = f'{rel.parent}-cont/{ck.name}'
"""
    new = """            if str(src).startswith(str(F / 'runs')) and (src / '.hf_uploaded').exists():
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
"""
    if new not in s:
        assert s.count(old) == 1
        (G / 'hb_fmdit/fmdit_upload.py.bak-20261117-1820').write_text(s)
        p.write_text(s.replace(old, new))
    compile(p.read_text(), str(p), 'exec')
    print('patched ok')
