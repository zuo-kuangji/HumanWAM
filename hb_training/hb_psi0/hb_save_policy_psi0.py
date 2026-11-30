"""Big-model checkpoint policy for Psi-Zero (2026-11-30 user, HumanWAM main bba917e, save_rule.large_models_20261130).

Installed by hb_psi0/hb_train.py after hb_inloop_psi0.install(), only when control/save-override/psi0-<HB_INLOOP_TASK>
exists with three fields "<fallback interval> <keep> [s1, s2, last]" (hb_args.py reads the first field):
* training checkpoints (full accelerate state, as before) only at the listed steps (~60 % / ~80 % rounded to 1000 + last):
  psi.trainers.trainer.should_save_training_checkpoint is replaced before scripts/train.py imports it;
* max_checkpoints_to_keep is raised to <keep> so the listed checkpoints are not rotated away;
* "best": after half of the training (completed step > max_training_steps // 2) every new low of the in-training nMSE
  (hb_inloop_core.InLoop, all-reduced -> identical on every rank) triggers a weights-only save (accelerator.save_model) to
  <run root>/best (newest only; <run root> = psi0-runs/<task>/<tag>), with hb_best.json and logs/best-saves.jsonl.
"""
import json
import os
import shutil
import time
from pathlib import Path

G = Path("/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109")


def _rank():
    return int(os.environ.get("RANK", "0"))


def _say(*a):
    if _rank() == 0:
        print("HB_SAVE", *a, flush=True)


def read_override(task):
    p = G / "control" / "save-override" / f"psi0-{task}"
    if not task or not p.is_file():
        return None
    f = p.read_text().split(None, 2)
    if len(f) < 3:
        return None
    lst = sorted({int(x) for x in f[2].replace("[", "").replace("]", "").replace(" ", "").replace("\n", "").split(",") if x})
    return int(f[0]), int(f[1]), lst


def make_should_save(save_list):
    s = set(save_list)

    def should_save_training_checkpoint(completed_step, checkpointing_steps, max_training_steps):
        if completed_step <= 0 or max_training_steps <= 0:
            raise ValueError("checkpoint step values must be positive")
        return completed_step in s or completed_step == max_training_steps

    return should_save_training_checkpoint


def best_step_hook(trainer, done, rec, half, save_fn):
    """rank-consistent: rec is the all-reduced in-loop record of this step (or None); returns True when best was saved"""
    if rec is None or int(rec.get("step", -1)) != done or "nmse" not in rec or done <= half:
        return False
    v = float(rec["nmse"])
    cur = getattr(trainer, "_hb_best", None)
    if cur is not None and v >= cur[0]:
        return False
    trainer._hb_best = (v, done)
    save_fn(trainer, done, v, half)
    return True


def save_best(trainer, step, nmse, half):
    acc = trainer.accelerator
    root = Path(trainer.project_dir).parents[2]
    best, tmp = root / "best", root / "best.tmp"
    t0 = time.time()
    if acc.is_main_process:
        shutil.rmtree(tmp, ignore_errors=True)
    acc.wait_for_everyone()
    failed = False
    try:  # a failed best save must not stop training; every rank still reaches the barrier below
        acc.save_model(trainer.model, str(tmp), max_shard_size="100GB")
    except Exception as e:  # noqa: BLE001
        failed = True
        print(f"HB_SAVE best save_model failed at step {step} (rank {_rank()}): {e!r}", flush=True)
    acc.wait_for_everyone()
    if acc.is_main_process and not failed and (tmp / "model.safetensors").is_file():
        try:
            rec = {"step": step, "nmse": nmse, "half": half, "max_steps": int(trainer.max_training_steps),
                   "project_dir": str(trainer.project_dir), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "rule": "user 2026-11-30: after half of the steps, every new in-training nMSE low -> best (newest only)"}
            (tmp / "hb_best.json").write_text(json.dumps(rec, indent=1))
            shutil.rmtree(best, ignore_errors=True)
            os.rename(tmp, best)
            (root / "logs").mkdir(exist_ok=True)
            with open(root / "logs" / "best-saves.jsonl", "a") as f:
                f.write(json.dumps({**rec, "save_s": round(time.time() - t0, 1)}) + "\n")
            _say(f"step {step}: new best nMSE {nmse:.5f} after half ({half}) -> {best} ({time.time() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001 - never stop training
            print(f"HB_SAVE best move failed at step {step}: {e!r}", flush=True)
    acc.wait_for_everyone()


def install_psi0():
    ov = read_override(os.environ.get("HB_INLOOP_TASK", ""))
    if ov is None:
        return False
    _interval, keep, save_list = ov
    ba = os.environ.get("HB_BEST_AFTER")
    best_after = int(ba) if ba not in (None, "") else None
    import psi.trainers.trainer as TM
    from psi.trainers import finetune as F
    import hb_inloop_core as C

    TM.should_save_training_checkpoint = make_should_save(save_list)

    orig_write = C.InLoop._write

    def _write(self, rec):
        self.hb_last = rec  # every rank: rec comes from the all-reduce
        return orig_write(self, rec)

    C.InLoop._write = _write

    FT = F.FinetuneTrainer
    orig_step = FT.step

    def step(self, batch_input, global_step, local_step):
        out = orig_step(self, batch_input, global_step, local_step)
        try:
            sync = bool(out[0])
        except Exception:  # noqa: BLE001
            sync = False
        if not getattr(self, "_hb_keep_set", False):
            if (self.train_cfg.max_checkpoints_to_keep or 0) < keep:
                self.train_cfg.max_checkpoints_to_keep = keep
            self._hb_keep_set = True
        if sync:
            done = int(global_step) + 1
            half = best_after if best_after is not None else int(self.max_training_steps) // 2
            ev = getattr(self, "_hb_inloop", None)
            rec = getattr(getattr(ev, "il", None), "hb_last", None)
            best_step_hook(self, done, rec, half, save_best)
        return out

    FT.step = step
    _say(f"psi0 installed: checkpoints at {save_list} (+ last), keep {keep}, best after "
         f"{'half' if best_after is None else best_after}")
    return True
