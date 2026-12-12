"""2026-12-12 hb训练部署: big-model checkpoint rule for FastWAM (user 2026-11-30, HumanWAM REPRODUCIBILITY / protocol.yaml), the same
policy as hb_psi0/hb_save_policy_psi0.py. Installed by hb_fastwam_train.py after hb_inloop_fastwam.install(), only when
HB_FW_SAVE_STEPS="s1,s2,last" is set:
* full checkpoints (weights + accelerate state) only at the listed steps (~60 % / ~80 %) and at max_steps (native final save);
* "best": after half of max_steps every new low of the in-training nMSE -> weights-only save on rank 0 to <run root>/best
  (step_NNNNNN.pt, newest only, hb_best.json; <run root> = parent of output_dir) + <run root>/logs/best-saves.jsonl.
The in-loop record is all-reduced, so every rank takes the same decision. A failed best save never stops training."""
import json
import os
import shutil
import time
from pathlib import Path


class _Steps(int):
    """save_every stand-in: 'self.save_every > 0 and step % self.save_every == 0' is true exactly at the listed steps"""

    def __new__(cls, steps):
        o = int.__new__(cls, 1)
        o.steps = frozenset(int(s) for s in steps)
        return o

    def __rmod__(self, step):
        return 0 if int(step) in self.steps else 1


def _say(*a):
    if int(os.environ.get("RANK", "0")) == 0:
        print("HB_FW_SAVE", *a, flush=True)


def _save_best(tr, step, nmse, half):
    acc = tr.accelerator
    root = Path(tr.cfg.output_dir).parent
    best, tmp = root / "best", root / "best.tmp"
    acc.wait_for_everyone()
    if acc.is_main_process:
        t0 = time.time()
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            acc.unwrap_model(tr.model).save_checkpoint(str(tmp / f"step_{step:06d}.pt"), optimizer=None, step=step)
            rec = {"step": step, "nmse": nmse, "half": half, "max_steps": int(tr.max_steps), "output_dir": str(tr.cfg.output_dir),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "rule": "user 2026-11-30: after half of the steps, every new in-training nMSE low -> best (newest only)"}
            (tmp / "hb_best.json").write_text(json.dumps(rec, indent=1))
            shutil.rmtree(best, ignore_errors=True)
            os.rename(tmp, best)
            (root / "logs").mkdir(exist_ok=True)
            with open(root / "logs" / "best-saves.jsonl", "a") as f:
                f.write(json.dumps({**rec, "save_s": round(time.time() - t0, 1)}) + "\n")
            _say(f"step {step}: new best nMSE {nmse:.5f} after half ({half}) -> {best} ({time.time() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001
            print(f"HB_FW_SAVE best save failed at step {step}: {e!r}", flush=True)
    acc.wait_for_everyone()


def install():
    steps = sorted({int(x) for x in os.environ["HB_FW_SAVE_STEPS"].split(",") if x.strip()})
    from fastwam import trainer as T
    import hb_inloop_core as C  # on sys.path once hb_inloop_fastwam was imported
    WT = T.Wan22Trainer
    init0, eval0, write0 = WT.__init__, WT.evaluate, C.InLoop._write

    def _write(self, rec):
        self.hb_last = rec  # every rank
        return write0(self, rec)

    def __init__(self, *a, **kw):
        init0(self, *a, **kw)
        last = int(self.max_steps)
        assert steps and steps[-1] == last, (steps, last)
        self.save_every = _Steps([s for s in steps if s < last])  # max_steps is always saved by the native loop

    def evaluate(self):
        out = eval0(self)
        rec = getattr(getattr(getattr(self, "_hb_inloop", None), "il", None), "hb_last", None)
        step, half = int(self.global_step), int(self.max_steps) // 2
        if rec and int(rec.get("step", -1)) == step and "nmse" in rec and step > half:
            v, cur = float(rec["nmse"]), getattr(self, "_hb_best", None)
            if cur is None or v < cur:
                self._hb_best = v
                _save_best(self, step, v, half)
        return out

    C.InLoop._write, WT.__init__, WT.evaluate = _write, __init__, evaluate
    _say(f"fastwam installed: checkpoints at {steps}, best after half")
