"""2026-11-15 22:xx: A18 pour water cropped v2 (@44cdd57) / A17 unscrew bottle cropped v2 (@3520b70), 100 episodes each:
hash of every downloaded data/videos/meta file against the Hub; the features the H2 2-camera GR00T view reads (state 75,
projected gravity, body_target 31, hands 44, head + chest images) identical to the v1 data the earlier H2 runs used."""
import hashlib, json, os, sys
from pathlib import Path
try:
    import huggingface_hub  # noqa
except ImportError:
    py = str(Path(__file__).resolve().parent / "envs/psi0/bin/python")
    os.execv(py, [py, __file__, *sys.argv[1:]])
from huggingface_hub import HfApi
P = Path(sys.argv[1])
TASKS = {"a18cr2": ("a18-pour-water-cropped-v2-44cdd57", "humanoid-benchmark/a18-pour-water-expert-cropped-v2",
                    "44cdd5715f4681038bd0bdf377e7705585a831c3", 100, 66850, P / "a18-h2-dataset-audit-8e956a10/dataset"),
         "a17cr2": ("a17-unscrew-bottle-cropped-v2-3520b70", "humanoid-benchmark/a17-unscrew-bottle-expert-cropped-v2",
                    "3520b70f0cc30fec10c5d806167c791cbbfea718", 100, 75184, P / "a17-unscrew-bottle-v1-407e6e2/data")}
USED = ["observation.state", "observation.projected_gravity", "action.body_target", "action.hands",
        "observation.images.head", "observation.images.chest"]
NAME, REPO, REV, N, FRAMES, OLD = TASKS[sys.argv[2]]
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
ref = json.load(open(OLD / "meta/info.json"))


def key(i, ks):
    return {k: (i["features"][k].get("dtype"), i["features"][k].get("shape"), i["features"][k].get("names")) for k in ks}


same_used = all(k in info["features"] for k in USED) and key(info, USED) == key(ref, USED)
eps = [json.loads(l) for l in open(d / "meta/episodes.jsonl") if l.strip()]
print(NAME, "hub entries", len(man), "checked", checked, "ok", ok, "mismatch", mism, "missing", miss,
      "| episodes", info["total_episodes"], "jsonl", len(eps), "frames", info["total_frames"], "fps", info["fps"],
      "| used features identical to v1:", same_used)
bad = (mism or miss or not checked or info["total_episodes"] != N or len(eps) != N or info["fps"] != 30 or not same_used
       or info["total_frames"] != FRAMES or [e["episode_index"] for e in eps] != list(range(N))
       or sum(e["length"] for e in eps) != info["total_frames"])
sys.exit(1 if bad else 0)
