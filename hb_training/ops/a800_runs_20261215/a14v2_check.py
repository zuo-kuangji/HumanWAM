"""2026-11-14: A14 v2 (@8411a6da) download check: hash of every downloaded data / meta / head + chest video file
against the Hub (LFS sha256 / git blob sha1); 100 episodes, 185,638 frames, 30 fps; action.planner [7] with the
names of the a14 training guide 2.2; state75 + gravity3, body_target 31, hands 44."""
import hashlib, json, os, sys
from pathlib import Path
try:
    import huggingface_hub  # noqa
except ImportError:
    py = str(Path(__file__).resolve().parent / "envs/psi0/bin/python")
    os.execv(py, [py, __file__, *sys.argv[1:]])
from huggingface_hub import HfApi
REPO, REV = "humanoid-benchmark/a14-unscrew-bulb-expert-v2", "8411a6dac45d0097d6068a60307de0c2e3b621a7"
P = Path(sys.argv[1])
d = P / "a14-unscrew-bulb-v2-8411a6d/data"
tok = Path("/root/.hb-secrets/hf_token").read_text().strip()
info_hub = HfApi(token=tok).dataset_info(REPO, revision=REV, files_metadata=True)
man = {sb.rfilename: (sb.lfs.sha256 if sb.lfs else "git:" + sb.blob_id) for sb in info_hub.siblings}
want = lambda p: p.startswith(("data/", "meta/")) or (p.startswith("videos/") and (
    "/observation.images.head/" in p or "/observation.images.chest/" in p))


def fh(f, h):
    b = f.read_bytes()
    if h.startswith("git:"):
        return "git:" + hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    return hashlib.sha256(b).hexdigest()


ok = miss = mism = 0
for p, h in man.items():
    if not want(p):
        continue
    f = d / p
    if not f.is_file():
        miss += 1; print("MISSING", p); continue
    if fh(f, h) == h:
        ok += 1
    else:
        mism += 1; print("MISMATCH", p)
info = json.load(open(d / "meta/info.json"))
F = info["features"]
eps = [json.loads(l) for l in open(d / "meta/episodes.jsonl") if l.strip()]
names = F["action.planner"].get("names")
print("checked", ok + mism, "ok", ok, "mismatch", mism, "missing", miss, "| episodes", info["total_episodes"], len(eps),
      "frames", info["total_frames"], "fps", info["fps"], "| planner", F["action.planner"]["dtype"], F["action.planner"]["shape"],
      names, "| state", F["observation.state"]["shape"], "body", F["action.body_target"]["shape"], "hands", F["action.hands"]["shape"],
      "| videos", sorted(k for k, v in F.items() if v.get("dtype") == "video"))
bad = (mism or miss or not ok or info["total_episodes"] != 100 or len(eps) != 100 or info["total_frames"] != 185638
       or info["fps"] != 30 or F["action.planner"]["shape"] != [7] or F["observation.state"]["shape"] != [75]
       or F["action.body_target"]["shape"] != [31] or F["action.hands"]["shape"] != [44]
       or F["observation.projected_gravity"]["shape"] != [3])
sys.exit(1 if bad else 0)
