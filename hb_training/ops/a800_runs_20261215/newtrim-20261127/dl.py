import os, socket, sys, fnmatch
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co')) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi, snapshot_download
root, rid, pre, c1, c2 = sys.argv[1:6]
tok = open('/root/.hb-secrets/hf_token').read().strip(); api = HfApi(token=tok)
sha = [c.commit_id for c in api.list_repo_commits(rid, repo_type='dataset') if c.commit_id.startswith(pre)][0]
info = api.dataset_info(rid, revision=sha, files_metadata=True)
pats = ['data/*', 'meta/*', 'sim/*', 'training/*', f'videos/*/observation.images.{c1}/*', f'videos/*/observation.images.{c2}/*', 'README.md', 'SHA256SUMS', 'export_verified.json']
want = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in pats)]
for i in range(5):
    snapshot_download(rid, repo_type='dataset', revision=sha, local_dir=os.path.join(root, 'data'), token=tok, max_workers=8, allow_patterns=pats)
    bad = [f.rfilename for f in want if not os.path.isfile(os.path.join(root, 'data', f.rfilename)) or (f.size is not None and os.path.getsize(os.path.join(root, 'data', f.rfilename)) != f.size)]
    print('round', i, 'files', len(want), 'missing/size-mismatch', len(bad), bad[:5], flush=True)
    if not bad: break
assert not bad
open(os.path.join(root, 'HF_REVISION'), 'w').write(sha + '\n'); print('OK', sha)
