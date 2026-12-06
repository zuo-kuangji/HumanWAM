"""Big-model checkpoint policy for GR00T (HF Trainer), 2026-11-30 user (HumanWAM main bba917e, save_rule.large_models_20261130).

* Checkpoints only at the steps listed in HB_SAVE_LIST (e.g. "13000,18000,22000" = ~60 % / ~80 % rounded to 1000 + last).
  The trainer's interval saves are overridden in on_step_end (this callback runs after DefaultFlowCallback).
* "best": after half of the training (step > max_steps // 2) every new low of the in-training nMSE (hb_inloop_eval, every
  250 steps, identical on every rank after its all-reduce) triggers one extra WEIGHTS-ONLY save that replaces
  <output_dir>/best (only the newest is kept). User: 「怎么也要从训练的后一半开始」. The early stop keeps / evaluates /
  uploads best. A best step that is also a list step keeps its full checkpoint; best gets hard links of its weights.
* save_total_limit must not rotate the listed checkpoints away: the launcher passes a large limit with this policy.
Env: HB_SAVE_LIST (required to install), HB_BEST_AFTER (default max_steps // 2; -1 = no best saves).
Log lines start with "HB_SAVE". Everything is rank-consistent: the decision uses only global_step and the all-reduced nMSE.
"""
import json
import os
import shutil
import time
from pathlib import Path

RANK = int(os.environ.get("RANK", "0"))
NOT_COPIED = ("optimizer", "scheduler", "rng_state", "global_step", "latest", "zero_to_fp32", "scaler")


def _say(*a):
    if RANK == 0:
        print("HB_SAVE", *a, flush=True)


def parse_list(s):
    return sorted({int(x) for x in str(s).replace("[", "").replace("]", "").replace(" ", "").split(",") if x})


class SavePolicy:
    """transformers TrainerCallback (duck-typed); inloop = the InLoopMSE callback instance (or None)"""

    def __init__(self, save_list, inloop=None, best_after=None):
        self.save_list = set(save_list)
        self.inloop = inloop
        self.best_after = best_after
        self.best = None          # (nmse, step) of the newest best
        self.pending_best = None  # step whose save is a best save
        self.orig_only_model = None

    def _half(self, state):
        if self.best_after is not None:
            return self.best_after
        return int(state.max_steps) // 2

    def on_step_end(self, args, state, control, **kw):
        step = int(state.global_step)
        if self.best is None and not getattr(self, "_restored", False):  # 2026-12-06: resumed segment keeps the best
            self._restored = True
            try:
                rec = json.loads((Path(args.output_dir) / "best" / "hb_best.json").read_text())
                self.best = (float(rec["nmse"]), int(rec["step"]))
                _say(f"restored best {self.best} from best/hb_best.json")
            except Exception:  # noqa: BLE001 - fresh run: no best yet
                pass
        listed = step in self.save_list
        is_best = False
        half = self._half(state)
        if half >= 0 and step > half and self.inloop is not None and getattr(self.inloop, "results", None):
            r = self.inloop.results[-1]
            if int(r.get("step", -1)) == step and "nmse" in r:
                v = float(r["nmse"])
                if self.best is None or v < self.best[0]:
                    self.best = (v, step)
                    is_best = True
        control.should_save = bool(listed or is_best)
        if is_best:
            self.pending_best = step
            if not listed:  # weights only (no optimizer / scheduler / rng): restored in on_save
                self.orig_only_model = args.save_only_model
                args.save_only_model = True
            _say(f"step {step}: new best nMSE {self.best[0]:.5f} after half ({half}) -> best save"
                 f"{' (also a listed checkpoint)' if listed else ' (weights only)'}")
        elif listed:
            _say(f"step {step}: listed checkpoint")
        return control

    def on_save(self, args, state, control, **kw):
        step = int(state.global_step)
        if self.orig_only_model is not None:
            args.save_only_model = self.orig_only_model
            self.orig_only_model = None
        if self.pending_best != step:
            return control
        self.pending_best = None
        if not state.is_world_process_zero:
            return control
        t0 = time.time()
        out = Path(args.output_dir)
        ck = out / f"checkpoint-{step}"
        tmp, best = out / "best.tmp", out / "best"
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            if step in self.save_list:
                tmp.mkdir()
                for p in ck.iterdir():
                    if p.is_file() and not p.name.startswith(NOT_COPIED):
                        os.link(p, tmp / p.name)
                    elif p.is_dir() and not p.name.startswith(NOT_COPIED):
                        shutil.copytree(p, tmp / p.name, copy_function=os.link)
            else:
                os.rename(ck, tmp)
                for p in list(tmp.iterdir()):
                    if p.name.startswith(NOT_COPIED):
                        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            rec = {"step": step, "nmse": self.best[0], "half": self._half(state), "max_steps": int(state.max_steps),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "rule": "user 2026-11-30: after half of the steps, every new in-training nMSE low -> best (newest only)"}
            (tmp / "hb_best.json").write_text(json.dumps(rec, indent=1))
            shutil.rmtree(best, ignore_errors=True)
            os.rename(tmp, best)
            with open(out.parent / "logs" / "best-saves.jsonl", "a") as f:
                f.write(json.dumps({**rec, "move_s": round(time.time() - t0, 1)}) + "\n")
            _say(f"step {step}: best -> {best} ({time.time() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001 - never stop training
            print(f"HB_SAVE best move failed at step {step}: {e!r}", flush=True)
        return control


def install_groot():
    """wrap Gr00tTrainer.__init__ (after hb_inloop_eval did) so every trainer gets the policy as its LAST callback"""
    if not os.environ.get("HB_SAVE_LIST"):
        return
    save_list = parse_list(os.environ["HB_SAVE_LIST"])
    ba = os.environ.get("HB_BEST_AFTER")
    best_after = int(ba) if ba not in (None, "") else None
    from transformers import TrainerCallback
    from gr00t.experiment.trainer import Gr00tTrainer

    cb_cls = type("HBSavePolicy", (SavePolicy, TrainerCallback), {})
    _orig_init = Gr00tTrainer.__init__

    def __init__(self, *a, **k):
        _orig_init(self, *a, **k)
        inloop = next((c for c in self.callback_handler.callbacks if type(c).__name__ == "HBInLoopMSE"), None)
        self.add_callback(cb_cls(save_list, inloop, best_after))
        _say(f"installed: checkpoints at {save_list}, best after "
             f"{'half' if best_after is None else best_after}, in-loop MSE {'found' if inloop else 'MISSING'}")

    Gr00tTrainer.__init__ = __init__
