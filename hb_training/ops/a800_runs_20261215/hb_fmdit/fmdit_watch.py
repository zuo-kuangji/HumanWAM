"""2026-11-17 FM-DiT push: poll humanoid-benchmark/fm-dit every 2 min; every new <task>/<variant>/step-NNNNNN/ checkpoint
is downloaded (size + sha256 checked against protocol.json), its dataset mapped to our local copy (same name, same
episode count and frame count), and appended to $F/jobs.txt for the pool (fmdit_pool.sh). Unknown datasets are only
reported (UNMAPPED). Steps / workers / lr come from $F/watch.json (editable while running)."""
import hashlib
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

P = Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z')
F = P / 'policies-20261109/fmdit'
TOK = Path('/root/.hb-secrets/hf_token').read_text().strip()
api = HfApi(token=TOK)
REPO = 'humanoid-benchmark/fm-dit'
LOCAL = {
    'a20-basket-transfer-pre-reach-trim-expert-v2': 'basket-trimv2-c4df4d4/data',
    'a10-trolley-push-expert-v3': 'a10-trolley-push-v3-6e410c5/data',
    'a3-fridge-open-expert-v4': 'a3-fridge-open-v4-6393d4a/data',
    'a7-cabinet-close-expert-v4': 'a7-cabinet-close-v4-90cc2b5/data',
    'b5-chair-push-expert-v1': 'b5-chair-push-v1-b85b7e9/data',
    'b5-chair-push-standing-start-expert-v1': 'b5-chair-push-standing-start-v1-913f5a1/data',
    'b8-table-wipe-expert-v1': 'b8-table-wipe-v1-3b2e618/data',
    'c6-bathroom-door-fetch-expert-v1': 'c6-bathroom-door-fetch-v1-3afba69/data',
    'b6-pedal-bin': 'b6-pedal-bin-v6-ad2f5bf/data',
    'b1-riceball-microwave-expert-v1': 'b1-riceball-microwave-v1-36da298/data',
    'b7-black-clothes-hamper-expert-v1': 'b7-black-clothes-hamper-v1-1bb002a/data',
    'b7-black-clothes-hamper': 'b7-black-clothes-hamper-trim-949da46/data',
    'a17-unscrew-bottle-expert-cropped-v2': 'a17-unscrew-bottle-cropped-v2-3520b70/data',
    'a18-pour-water-expert-cropped-v2': 'a18-pour-water-cropped-v2-44cdd57/data',
    'a14-unscrew-bulb-expert-v2': 'a14-unscrew-bulb-v2-8411a6d/data',
    'a17-unscrew-bottle-expert-v1': 'a17-unscrew-bottle-v1-407e6e2/data',
    'a14-unscrew-bulb-expert-v1': 'a14-unscrew-bulb-v1-b4390fc/data',
}


def log(*a):
    with open(F / 'logs/watch.log', 'a') as f:
        f.write(time.strftime('%F %T ') + ' '.join(str(x) for x in a) + '\n')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def episodes_spec(eps):
    eps = list(eps)
    if eps == list(range(eps[0], eps[-1] + 1)):
        return f'{eps[0]}:{eps[-1] + 1}'
    return ','.join(map(str, eps))


def local_frames(root, eps):
    lengths = {}
    for line in (root / 'meta/episodes.jsonl').read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            lengths[e['episode_index']] = e['length']
    return sum(lengths.get(i, 0) for i in eps), all(i in lengths for i in eps)


def main():
    seen = set()
    while True:
        try:
            cfgw = json.loads((F / 'watch.json').read_text())
            files = [f.path for f in api.list_repo_tree(REPO, recursive=True) if hasattr(f, 'size')]
            ckpts = sorted({f.rsplit('/', 1)[0] for f in files if f.endswith('/protocol.json') and '/step-' in f})
            best = {}
            for ck in ckpts:  # only the latest step of every task/variant
                key = ck.rsplit('/', 1)[0]
                if key not in best or int(ck.rsplit('-', 1)[1]) > int(best[key].rsplit('-', 1)[1]):
                    best[key] = ck
            for ck in sorted(best.values()):
                if ck.startswith('b8-'):  # user 2026-11-17 17:3x: B8 table wipe not wanted
                    seen.add(ck)
                    continue
                if ck in seen or any(p.endswith('-cont') for p in ck.split('/')):  # our own -cont uploads are never new jobs
                    continue
                parts = ck.split('/')
                jid = (parts[0].split('-')[0] + '_' + '_'.join(parts[1:-1])).replace('.', '')
                if (F / 'claims' / jid).exists() or any(l.split()[:1] == [jid] for l in
                                                        (F / 'jobs.txt').read_text().splitlines()):
                    seen.add(ck)
                    continue
                dst = F / 'hf'
                for name in ('protocol.json', 'config.json', 'model.pt'):
                    hf_hub_download(REPO, f'{ck}/{name}', local_dir=str(dst), token=TOK)
                d = dst / ck
                proto = json.loads((d / 'protocol.json').read_text())
                if sha256(d / 'model.pt') != proto['files']['model.pt']['sha256']:
                    log('SHA_MISMATCH', ck)
                    continue
                cfg = json.loads((d / 'config.json').read_text())
                if cfg['policy']['policy'] != 'fm_dit':
                    log('NOT_FMDIT', ck, cfg['policy']['policy'])
                    seen.add(ck)
                    continue
                name = cfg['dataset']['name']
                eps = cfg['dataset']['train_episodes']
                if name in LOCAL:
                    root = P / LOCAL[name]
                else:  # collaborators' local dataset names differ: match by episode count + frame count
                    hits = []
                    for rel in sorted(set(LOCAL.values())):
                        r = P / rel
                        try:
                            n, okk = local_frames(r, eps)
                        except Exception:  # noqa: BLE001
                            continue
                        if okk and n == cfg['dataset']['train_frames']:
                            hits.append(r)
                    if len(hits) > 1:  # a14 v1 / v2 share the frame count: the planner contract is v2
                        want = 'v2' if cfg['contract']['name'].endswith('planner') else 'v1'
                        hits = [h for h in hits if f'-{want}-' in str(h)] or hits
                    if len(hits) != 1:
                        log('UNMAPPED', ck, name, len(eps), cfg['dataset'].get('train_frames'), 'candidates', [str(h) for h in hits])
                        seen.add(ck)
                        continue
                    root = hits[0]
                    log('MATCHED_BY_FRAMES', ck, name, '->', root)
                frames, ok = local_frames(root, eps)
                if not ok or frames != cfg['dataset']['train_frames']:
                    log('FRAME_MISMATCH', ck, name, 'local', frames, 'ckpt', cfg['dataset']['train_frames'])
                    seen.add(ck)
                    continue
                line = ' '.join(map(str, [jid, root, cfg['contract']['name'], episodes_spec(eps), d, cfgw['steps'],
                                          cfgw['lr'], cfgw['warmup'], cfgw['save_every'], cfgw['workers']]))
                with open(F / 'jobs.txt', 'a') as f:
                    f.write(line + '\n')
                log('QUEUED', ck, '->', line)
                seen.add(ck)
        except Exception as e:  # noqa: BLE001
            log('ERROR', repr(e)[:300])
        if '--once' in sys.argv:
            break
        time.sleep(120)


if __name__ == '__main__':
    main()
