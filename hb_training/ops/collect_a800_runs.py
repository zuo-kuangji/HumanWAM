"""Copy the A800 run scripts that the hourly sync (hb_sync_main.py) does not cover into ops/a800_runs_20261215/.

    python3 hb_training/ops/collect_a800_runs.py            list what would be copied
    python3 hb_training/ops/collect_a800_runs.py --go       copy (the caller commits)

Only files whose content is in no commit of this clone are taken. Files that look like they hold a secret are never
copied: they are listed, and --go refuses to run.
"""
import glob
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
G = R.parent / "policies-20261109"
D = R / "hb_training/ops/a800_runs_20261215"
N = "control/gc20261129/notion/"
PATS = [N + "mix/*.sh", N + "mix/*.tab", N + "mix/c6_div.py", N + "mix/plan-rank?", N + "*.sh", N + "up_*.py",
        N + "stage_exp.py", "control/gc20261129/tail_big_v3.sh", "control/gc20261129/fwb8/*.sh",
        "control/gc20261129/fwb8/*.py", "control/gc20261129/fl/*.sh", "control/gc20261129/fl/*.py",
        "control/gc20261129/fl/*.patch", "control/gc20261129/fl2/*.patch", "control/gc20261129/stopat/*.patch",
        "control/gc20261128/up_*.py", "control/psi0up/up_*.py", "control/psi0up/wait_*.sh",
        "control/fwup/up_fastwam_new12.py", "control/fw12/reg.py", "control/tail-20261129/*.sh",
        "control/notion-small-20261128/*.sh", "control/notion-small-20261128/*.patch",
        "control/stop_a12c_20261215.py", "newtask*/*.py", "newtask*/*.sh", "newtask*.sh", "newtask*/tasks.txt",
        "newtrim*/*.py", "newtrim*/*.sh", "newtrim*.sh", "newtrim*.py", "*_prep_2026112*.sh", "*_setup.py",
        "*_check.py", "b5c-20261128/*.sh", "odeb7-20261128/*.py", "odeb7-20261128/*.sh", "odeb7-20261128/*.patch",
        "fmdit58-20261128/*.py", "fmdit58-20261128/*.sh", "fmdit58-20261128/*.patch",
        "pause-residual-20261127/*.py", "hb_flash/*.py", "hb_flash/*.sh", "hb_ode/*.sh", "hb_small/*.sh",
        "hb_fmdit/*.py", "hb_fmdit/*.sh", "hb_ablation/*.sh", "hb_act_seeded/*.sh", "hb_gq_claim.sh",
        "hb_relay2.sh", "hb_sync_main.py", "hb_gpulog.sh", "hb_gpu_report.sh", "fastwam/model-*.yaml"]
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|PRIVATE KEY-----|"
                    rb"AKIA[0-9A-Z]{16}|AKLT[A-Za-z0-9]{20,}|LTAI[A-Za-z0-9]{12,}|"
                    rb"(?i:password|passwd|secret_key|access_key)\s*[=:]\s*['\"][^'\"$]{6,}")


def git(*a):
    return sp.run(["git", "-C", str(R), *a], check=True, capture_output=True, text=True).stdout.strip()


def main():
    known = {x.split()[0] for x in git("rev-list", "--objects", "--all").splitlines()}
    new, bad, big = [], [], []
    for p in PATS:
        for f in map(Path, sorted(glob.glob(str(G / p)))):
            if not f.is_file() or f.is_symlink() or ".bak" in f.name or f in new or f in bad:
                continue
            if git("hash-object", str(f)) in known:
                continue
            if f.stat().st_size > 300_000:
                big.append(f)
            elif SECRET.search(f.read_bytes()):
                bad.append(f)
            else:
                new.append(f)
    for f in new:
        print("new", f.stat().st_size, f.relative_to(G))
    print(len(new), "files,", sum(f.stat().st_size for f in new), "bytes; secret-like (not copied):",
          [str(f.relative_to(G)) for f in bad], "; too large (not copied):", [str(f.relative_to(G)) for f in big])
    if "--go" in sys.argv:
        assert not bad, "secret-like files in the selection"
        for f in new:
            d = D / f.relative_to(G)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, d)
        print("copied to", D)


if __name__ == "__main__":
    main()
