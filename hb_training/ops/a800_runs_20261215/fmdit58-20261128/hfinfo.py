import socket
_o = socket.getaddrinfo
def gw(h, *a, **k):
    hh = h.decode() if isinstance(h, bytes) else h
    return _o('10.93.0.90', *a, **k) if hh and (hh.endswith('huggingface.co') or hh.endswith('hf.co')) else _o(h, *a, **k)
socket.getaddrinfo = gw
from huggingface_hub import HfApi
api = HfApi(token=open('/root/.hb-secrets/hf_token').read().strip())
for d in api.list_datasets(author='humanoid-benchmark'):
    i = d.id.split('/')[-1]
    if any(x in i for x in ('b8', 'table', 'wipe', 'a10', 'trolley', 'b6-pedal', 'b7-black', 'b7-green')):
        c = api.list_repo_commits(d.id, repo_type='dataset')
        print(i, 'main', c[0].commit_id[:8], c[0].created_at, c[0].title[:70], '| commits', len(c))
