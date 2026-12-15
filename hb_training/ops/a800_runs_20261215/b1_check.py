"""2026-11-14: B1 rice ball microwave v1 (@36da298, all 115 episodes): hash of every downloaded data/videos/meta file
against the Hub (LFS sha256 / git blob sha1); features / fps identical to basket-transfer-expert-v1 (b0ff522)."""
import hashlib, json, os, sys
from pathlib import Path
try:
    import huggingface_hub  # noqa
except ImportError:
    py = str(Path(__file__).resolve().parent / "envs/psi0/bin/python")
    os.execv(py, [py, __file__, *sys.argv[1:]])
from huggingface_hub import HfApi
NAME, REPO, REV, N = ("b1-riceball-microwave-v1-36da298", "humanoid-benchmark/b1-riceball-microwave-expert-v1",
                      "36da29817a11bc044f3c2ad09778e7266faddbda", 115)
P = Path(sys.argv[1])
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
key = lambda i: {k: (v.get("dtype"), v.get("shape"), v.get("names")) for k, v in i["features"].items()}
same = key(info) == key(ref)
eps = [json.loads(l) for l in open(d / "meta/episodes.jsonl") if l.strip()]
print(NAME, "hub entries", len(man), "checked", checked, "ok", ok, "mismatch", mism, "missing", miss,
      "| episodes", info["total_episodes"], "jsonl", len(eps), "frames", info["total_frames"], "sum_len", sum(e["length"] for e in eps),
      "fps", info["fps"], "| features identical to basket:", same)
bad = (mism or miss or not checked or info["total_episodes"] != N or len(eps) != N or info["fps"] != 30 or not same
       or [e["episode_index"] for e in eps] != list(range(N)) or sum(e["length"] for e in eps) != info["total_frames"])
sys.exit(1 if bad else 0)
