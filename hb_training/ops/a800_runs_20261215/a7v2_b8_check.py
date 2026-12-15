"""SHA-256 of every downloaded data/videos/meta file against the dataset's own manifest; features / fps / cameras
identical to the alignment standard basket-transfer-expert-v1 (b0ff522)."""
import hashlib, json, sys
from pathlib import Path
import os
try:
    import huggingface_hub  # noqa
except ImportError:  # re-run under the psi0 env (has huggingface_hub)
    py = str(Path(__file__).resolve().parent / "envs/psi0/bin/python")
    os.execv(py, [py, __file__, *sys.argv[1:]])
REVS = {"a7-cabinet-close-v2-aecf070": ("humanoid-benchmark/a7-cabinet-close-expert-v2", "aecf070ba960db618d51c20f2a63556e8749198e"),
        "b8-table-wipe-v1-3b2e618": ("humanoid-benchmark/b8-table-wipe-expert-v1", "3b2e6180508f84f70fda8b33cd3e41c14225f0b5")}


def hub_manifest(name):
    """LFS files: sha256 from the Hub; small files: git blob sha1 (prefixed 'git:')."""
    from huggingface_hub import HfApi
    tok = Path("/root/.hb-secrets/hf_token").read_text().strip()
    repo, rev = REVS[name]
    info = HfApi(token=tok).dataset_info(repo, revision=rev, files_metadata=True)
    return {sb.rfilename: (sb.lfs.sha256 if sb.lfs else "git:" + sb.blob_id) for sb in info.siblings}


def file_hash(f, h):
    b = f.read_bytes()
    if h.startswith("git:"):
        return "git:" + hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    return hashlib.sha256(b).hexdigest()
P = Path(sys.argv[1])
ref = json.load(open(P / "basket-current-dynamics-100-v21-b0ff522/data/meta/info.json"))
bad = 0
for name in ("a7-cabinet-close-v2-aecf070", "b8-table-wipe-v1-3b2e618"):
    d = P / name / "data"
    man = {}
    if (d / "SHA256SUMS.txt").is_file():
        for line in (d / "SHA256SUMS.txt").read_text().splitlines():
            if line.strip():
                h, p = line.split(None, 1); man[p.strip().lstrip("*").lstrip("./")] = h
    for cand in ("meta/payload_sha256.json", "meta/sha256.json", "meta/checksums.json"):
        if not man and (d / cand).is_file():
            m = json.load(open(d / cand)); m = m.get("files", m)
            man = {k: (v["sha256"] if isinstance(v, dict) else v) for k, v in m.items()}
    src = "dataset manifest"
    if not man:
        man = hub_manifest(name); src = "Hub LFS sha256 / git blob"
    ok = miss = mism = 0; checked = 0
    for p, h in man.items():
        if not p.startswith(("data/", "videos/", "meta/")):
            continue
        f = d / p
        if not f.is_file():
            miss += 1; continue
        checked += 1
        if file_hash(f, h) == h: ok += 1
        else: mism += 1; print("MISMATCH", name, p)
    info = json.load(open(d / "meta/info.json"))
    same_feat = {k: (v.get("dtype"), v.get("shape")) for k, v in info["features"].items()} == \
                {k: (v.get("dtype"), v.get("shape")) for k, v in ref["features"].items()}
    print(name, src, "manifest entries", len(man), "checked", checked, "ok", ok, "mismatch", mism, "missing", miss,
          "| episodes", info["total_episodes"], "frames", info["total_frames"], "fps", info["fps"],
          "| features identical to basket:", same_feat)
    if not same_feat:
        a, b = set(info["features"]), set(ref["features"])
        print("  only here:", sorted(a - b), "only basket:", sorted(b - a),
              "shape diffs:", [k for k in a & b if info["features"][k].get("shape") != ref["features"][k].get("shape")])
    if mism or miss or not man or info["total_episodes"] != 100 or info["fps"] != 30:
        bad += 1
sys.exit(1 if bad else 0)
