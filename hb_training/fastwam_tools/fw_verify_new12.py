"""CPU check of one FastWAM task: one real batch of 16 (augmentation + normalization v2 as in training), T5 cache, in-loop inputs, labels vs source."""
import json, os, sys
from pathlib import Path
import numpy as np, torch
t, prof = sys.argv[1:3]
G = Path(os.environ['G']); F = G / 'fastwam'
os.environ['HB_FW_PROFILE'] = prof
sys.path.insert(0, str(F / 'tools'))
sys.argv = ['x', 'seed=42']
torch.set_num_threads(4)
import hb_fastwam_train as H
D = F / 'data' / t
cfg = H.build({'data.train.dataset_dirs': [str(D)], 'data.train.text_embedding_cache_dir': str(F / 'text-cache/all'),
               'batch_size': 16, 'model.action_dit_pretrained_path': str(F / f'action-init-{prof}.pt')})
import fastwam.runtime as native
import hb_fastwam_aug, hb_fastwam_normv2
hb_fastwam_aug.install(); hb_fastwam_normv2.install()
from fastwam.utils import misc
wd = Path('/tmp/fw12-verify') / t; wd.mkdir(parents=True, exist_ok=True); misc.register_work_dir(str(wd))
tr, _ = native.build_datasets(cfg.data)
dl = torch.utils.data.DataLoader(tr, batch_size=16, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(42))
b = next(iter(dl))
def desc(x):
    if isinstance(x, dict): return {k: desc(v) for k, v in x.items()}
    if hasattr(x, 'shape'): return [list(x.shape), str(x.dtype), round(float(x.float().min()), 3), round(float(x.float().max()), 3)]
    return type(x).__name__
print('BATCH', t, 'len', len(tr), json.dumps(desc(b), default=str), flush=True)
# labels against the source dataset
import pyarrow.parquet as pq
I = json.loads((D / 'meta/hb_fastwam_interface.json').read_text()); src = Path(I['source'])
rel = sorted(p.relative_to(src) for p in src.glob('data/chunk-*/episode_*.parquet'))
dev = 0.0
for r in (rel[0], rel[len(rel) // 2], rel[-1]):
    a, s = pq.read_table(D / r), pq.read_table(src / r)
    c = lambda q, k: np.asarray(q[k].to_pylist(), np.float32)
    if prof == 'g1':
        A = [c(s, 'action.motion_token'), c(s, 'teleop.inspire_left_hand_cmd'), c(s, 'teleop.inspire_right_hand_cmd')]
        S = [c(s, 'observation.state')[:, :29], c(s, 'observation.inspire_left_hand_state'), c(s, 'observation.inspire_right_hand_state'), c(s, 'observation.projected_gravity')]
    else:
        A = [c(s, 'action.body_target'), c(s, 'action.hands')]; S = [c(s, 'observation.state'), c(s, 'observation.projected_gravity')]
    dev = max(dev, float(np.abs(c(a, 'action') - np.concatenate(A, 1)).max()), float(np.abs(c(a, 'observation.state') - np.concatenate(S, 1)).max()))
print('LABELS', t, 'max |copy - source| =', dev, {k: I[k] for k in ('episodes', 'frames', 'state_dim', 'action_dim', 'cameras', 'fps')}, I.get('hands', 'h2 targets')[:60], flush=True)
# in-loop inputs: prompts of the eval cache have a T5 cache, cameras are there
sys.path[:0] = [str(G / 'eval-action-mse'), str(G / 'eval-action-mse/adapters')]
import hashlib, hb_eval_common as E
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
m = E.load_meta(t, 'train10'); L = E.LAYOUTS[m['layout']]
miss = [p[:50] for p in m['prompts'].values() if not (F / 'text-cache/all' / (hashlib.sha256(DEFAULT_PROMPT.format(task=p).encode()).hexdigest() + f'.t5_len{int(cfg.data.train.context_len)}.wan22ti2v5b.pt')).exists()]
print('INLOOP', t, m['layout'], L['state_dim'], L['action_dim'], 'cams ok', set(H.CAMS) <= set(m['cams']), 'prompts', len(m['prompts']), 'missing T5', miss,
      'state ok', L['state_dim'] == H.SDIM and L['action_dim'] == H.ADIM, flush=True)
