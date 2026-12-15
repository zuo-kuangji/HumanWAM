"""2026-11-15 18:4x: A3 fridge open v4 (@6393d4a, all 125 episodes) / A7 cabinet close v4 (@90cc2b5, all 100 episodes): hash
of every downloaded data/videos/meta file against the Hub (LFS sha256 / git blob sha1); the features the G1 views read
(state 41, projected gravity, motion token, measured Inspire hands, head ego_view + chest) identical to
basket-transfer-expert-v1 (b0ff522). Hand action label = measured hands (user 2026-11-15), as every G1 task."""
import hashlib, json, os, sys
from pathlib import Path
try:
    import huggingface_hub  # noqa
except ImportError:
    py = str(Path(__file__).resolve().parent / "envs/psi0/bin/python")
    os.execv(py, [py, __file__, *sys.argv[1:]])
from huggingface_hub import HfApi
TASKS = {"a3v4": ("a3-fridge-open-v4-6393d4a", "humanoid-benchmark/a3-fridge-open-expert-v4",
                  "6393d4aaf8886f053130345d718b85d9d35160de", 125),
         "a7v4": ("a7-cabinet-close-v4-90cc2b5", "humanoid-benchmark/a7-cabinet-close-expert-v4",
                  "90cc2b52c3436daaef7de7c7840a6e73a31c9f18", 100)}
USED = ["observation.state", "observation.projected_gravity", "action.motion_token", "observation.inspire_left_hand_state",
        "observation.inspire_right_hand_state", "observation.images.ego_view", "observation.images.chest"]
P = Path(sys.argv[1])
NAME, REPO, REV, N = TASKS[sys.argv[2]]
d = P / NAME / "data"
tok = Path("/root/.hb-secrets/hf_token").read_text().strip()
info_hub = HfApi(token=tok).dataset_info(REPO, revision=REV, files_metadata=True)
man = {sb.rfilename: (sb.lfs.sha256 if sb.lfs else "git:" + sb.blob_id) for sb in info_hub.siblings}


def file_hash(f, h):
    b = f.read_bytes()
    if h.startswith("git:"):
        return "git:" + hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    return hashlib.sha256(b).hexdigest()


ok = miss = mism = checked = 0
for p, h in man.items():
    if not p.startswith(("data/", "videos/", "meta/")):
        continue
    f = d / p
    if not f.is_file():
        miss += 1; print("MISSING", p); continue
    checked += 1
    if file_hash(f, h) == h:
        ok += 1
    else:
        mism += 1; print("MISMATCH", p)
info = json.load(open(d / "meta/info.json"))
ref = json.load(open(P / "basket-current-dynamics-100-v21-b0ff522/data/meta/info.json"))


def key(i, ks):
    return {k: (i["features"][k].get("dtype"), i["features"][k].get("shape"), i["features"][k].get("names")) for k in ks}


same_used = all(k in info["features"] for k in USED) and key(info, USED) == key(ref, USED)
same_all = set(info["features"]) == set(ref["features"]) and key(info, info["features"]) == key(ref, ref["features"])
eps = [json.loads(l) for l in open(d / "meta/episodes.jsonl") if l.strip()]
print(NAME, "hub entries", len(man), "checked", checked, "ok", ok, "mismatch", mism, "missing", miss,
      "| episodes", info["total_episodes"], "jsonl", len(eps), "frames", info["total_frames"], "sum_len", sum(e["length"] for e in eps),
      "fps", info["fps"], "| used features identical to basket:", same_used, "| all features identical:", same_all,
      "| dataset_version", info.get("dataset_version"))
bad = (mism or miss or not checked or info["total_episodes"] != N or len(eps) != N or info["fps"] != 30 or not same_used
       or [e["episode_index"] for e in eps] != list(range(N)) or sum(e["length"] for e in eps) != info["total_frames"])
sys.exit(1 if bad else 0)
