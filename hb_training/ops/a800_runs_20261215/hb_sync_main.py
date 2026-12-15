"""Hourly sync of the live Humanoid Benchmark code into HumanWAM main (2026-11-29 user: bai merged into main a58c8d6, work on
main from now on; hb训练部署: three-way, main wins).

    python3 hb_sync_main.py [--dry]        (run in $P/HumanWAM-main, a worktree of $P/HumanWAM-bai on branch main)

1. The file selection of hb_sync_bai.py (unchanged, imported from its text) is copied into a fresh staging tree = LIVE.
2. BASE = the live tree as of the last sync ($G/control/hwsync/base/hb_training; first run: origin/bai:hb_training, which
   the hourly bai sync kept equal to the live tree).
3. Per file of LIVE: unchanged since BASE -> nothing (main's own edits are never reverted); changed (or new) and main
   still at BASE (or absent with no BASE) -> copied to main; main already equal -> BASE updated; changed on both sides
   -> CONFLICT, not pushed, reported. Files gone from LIVE are reported, never deleted on main.
4. Commit + push origin main (rebase once if main moved); report $G/control/hwsync/report.txt, log hwsync/sync.log."""
import os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

P = Path("/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z")
G = P / "policies-20261109"
R = Path(os.environ.get("HB_SYNC_REPO", str(P / "HumanWAM-main")))
W = G / "control" / "hwsync"; BASE = W / "base" / "hb_training"
DRY = "--dry" in sys.argv
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
                    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}")


def git(*a, check=True):
    return subprocess.run(["git", "-C", str(R), *a], check=check, capture_output=True, text=True)


def stage_live(dst_root):
    """run the copy phase of hb_sync_bai.py with its repository = dst_root (empty) -> dst_root/hb_training"""
    s = (G / "hb_sync_bai.py").read_text()
    s = s.replace('R = P / "HumanWAM-bai"', 'R = Path(os.environ["HB_STAGE_ROOT"])')
    a = s.index('    if git("branch", "--show-current")')
    b = s.index('    for d in DIRS:')
    s = s[:a] + s[b:]
    c = s.index('    bad = [str(p.relative_to(R))')
    d = s.index('\n\nif __name__ == "__main__":')
    s = s[:c] + '    return\n' + s[d:]
    os.environ["HB_STAGE_ROOT"] = str(dst_root)
    ns = {"__name__": "hb_sync_stage"}
    exec(compile(s, "hb_sync_bai.py(stage)", "exec"), ns)
    ns["main"]()
    return Path(dst_root) / "hb_training"


def same(a, b):
    return a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()


def main():
    W.mkdir(parents=True, exist_ok=True)
    if git("branch", "--show-current").stdout.strip() != "main":
        sys.exit(f"{R} is not on branch main")
    git("fetch", "-q", "origin", "main", "bai")
    if not DRY:
        git("merge", "--ff-only", "-q", "origin/main")
    if not BASE.exists():  # first run: the last bai sync = the live tree then
        tmp = W / "base.tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
        tar = subprocess.run(["git", "-C", str(R), "archive", "origin/bai", "hb_training"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=tar, check=True)
        if not DRY:
            os.replace(tmp, W / "base")
        else:
            globals()["BASE"] = tmp / "hb_training"
    st = Path(tempfile.mkdtemp(prefix="hwsync-"))
    live = stage_live(st)
    main_t = R / "hb_training"
    push, adopt, conflict, gone, skip = [], [], [], [], 0
    for f in sorted(p for p in live.rglob("*") if p.is_file()):
        rel = f.relative_to(live); b, m = BASE / rel, main_t / rel
        if b.is_file() and same(f, b):
            skip += 1
        elif m.is_file() and same(f, m):
            adopt.append(rel)
        elif (b.is_file() and m.is_file() and same(m, b)) or (not b.exists() and not m.exists()):
            push.append(rel)
        else:
            conflict.append((rel, "main changed" if m.is_file() else "deleted on main", "base" if b.is_file() else "new in live"))
    for b in sorted(p for p in BASE.rglob("*") if p.is_file()):
        if not (live / b.relative_to(BASE)).exists():
            gone.append(b.relative_to(BASE))
    bad = [str(r) for r in push if SECRET.search((live / r).read_bytes())]
    if bad:
        sys.exit(f"ABORT: secret-like content in {bad}")
    lines = [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" dry={DRY} push={len(push)} adopt={len(adopt)} skip={skip} conflict={len(conflict)} gone_from_live={len(gone)}"]
    lines += [f"PUSH {r}" for r in push] + [f"CONFLICT {r} ({why}; {b})" for r, why, b in conflict] + [f"GONE_FROM_LIVE (not deleted on main) {r}" for r in gone]
    head = None
    if push and not DRY:
        for r in push:
            (main_t / r).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(live / r, main_t / r)
        git("add", "-f", *[str(Path("hb_training") / r) for r in push])
        msg = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else f"hb_training: sync live adapter code ({time.strftime('%Y-%m-%d %H:%M')})"
        git("commit", "-q", "-m", msg, "-m", "Three-way sync (hb_sync_main.py): only files changed in the live tree since the last sync; main's own changes are kept.",
            "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
        ok = git("push", "-q", "origin", "main", check=False).returncode == 0
        if not ok:
            git("fetch", "-q", "origin", "main")
            ok = git("rebase", "-q", "origin/main", check=False).returncode == 0 and git("push", "-q", "origin", "main", check=False).returncode == 0
        head = git("rev-parse", "--short", "HEAD").stdout.strip()
        if ok:
            lines[0] += f" pushed {head}"
        else:  # 2026-11-29: no write credential on the cluster -> keep the patch for a manual push, leave main = origin/main
            git("rebase", "--abort", check=False)
            pf = W / f"pending-{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}.patch"
            pf.write_text(git("format-patch", "-1", "--stdout", "HEAD").stdout)
            git("reset", "-q", "--hard", "origin/main")
            lines[0] += f" PUSH_FAILED (patch {pf.name}; main reset to origin/main)"
            push = []
    if not DRY:
        for r in push + adopt:
            (BASE / r).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(live / r, BASE / r)
    shutil.rmtree(st, ignore_errors=True)
    rep = "\n".join(lines) + "\n"
    (W / ("report-dry.txt" if DRY else "report.txt")).write_text(rep)
    with open(W / "sync.log", "a") as fh:
        fh.write(lines[0] + (f" conflicts: {[str(c[0]) for c in conflict]}" if conflict else "") + "\n")
    print(rep)


if __name__ == "__main__":
    main()
