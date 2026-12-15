"""2026-11-14 16:xx user changes:
 - continuations 2000 steps, peak lr 0.3 x original (GR00T 3e-5; Psi-Zero every param group x 0.3), b256 GR00T continuation dropped
 - nodes 2,3 of relay item 54: GR00T B7 green v2 (120 ep) 2 nodes x 32, no accumulation
 - every DiT4DiT item moved right before the ACT pool (current D4D basket is stopped and re-run there from scratch)
    python cont2_setup.py <G> <P>
"""
import json, re, shutil, sys
from pathlib import Path

G, P = Path(sys.argv[1]), Path(sys.argv[2])
SUF = ".bak-cont2-20261114"


def backup(f):
    b = f.with_name(f.name + SUF)
    if not b.exists():
        shutil.copy2(f, b)


# 1. GR00T data key b7greenv2
f = G / "hb_groot/prepare_groot_data.py"
s = f.read_text()
if '"b7greenv2"' not in s:
    backup(f)
    old = [l for l in s.splitlines() if l.strip().startswith('"b7green":')]
    assert len(old) == 1, old
    new = old[0] + '\n    "b7greenv2": (P / "b7-green-clothes-hamper-v2-c12757e/data", None),  # HF b7-green-clothes-hamper @c12757e (v2 at the repo root), all 120 episodes (user 2026-11-14)'
    s = s.replace(old[0], new)
    compile(s, str(f), "exec"); f.write_text(s); print("PREP_KEY_ADDED")

# 2. Psi-Zero continuation: 2000 steps, save 1000, warmup 100, all LRs x 0.3
f = G / "hb_b512/psi0_cont_basketv2.sh"
s = f.read_text()
if "HB_CONT_LR_SCALE" not in s:
    backup(f)
    s = s.replace("# 4000 more steps from psi0-runs/basket/aligned ckpt_4000 (weights only, fresh optimizer / warmup / cosine), same\n",
                  "# 2000 more steps (user 16:xx: 2000, not 4000) from psi0-runs/basket/aligned ckpt_4000 (weights only, fresh optimizer),\n"
                  "# warmup 100 steps (5 %) to a REDUCED peak = 0.3 x every original learning rate (user rule: a continuation never\n"
                  "# re-warms to the full peak): action header / mm projector 1e-4 -> 3e-5, vision tower 1e-5 -> 3e-6, language\n"
                  "# backbone 1e-6 -> 3e-7; cosine to 0; checkpoints 1000 and 2000; same\n")
    old = 'assert d["global_batch"] == 512 and d["steps"] == 4000, d\n'
    assert s.count(old) == 1
    s = s.replace(old, 'assert d["global_batch"] == 512, d\n'
                       'd.update(steps=2000, save_steps=1000, warmup_steps=100, epochs_equivalent=round(2000 * 512 / r["frames"], 2),\n'
                       '         lr_scale=0.3, learning_rates={"action_header": 3e-5, "mm_projector": 3e-5, "vision_tower": 3e-6, "lang_backbone": 3e-7})\n')
    old = '[ "${#ARGS[@]}" -gt 50 ] || { echo "hb_args failed"; exit 5; }\n'
    assert s.count(old) == 1
    s = s.replace(old, old + '''export HB_CONT_LR_SCALE=0.3
for i in "${!ARGS[@]}"; do
  case "${ARGS[$i]}" in
    --train.learning_rate=1e-4) ARGS[$i]=--train.learning_rate=3e-5 ;;
    --model.mm-projector-lr=1e-4) ARGS[$i]=--model.mm-projector-lr=3e-5 ;;
    --model.vision-tower-lr=1e-5) ARGS[$i]=--model.vision-tower-lr=3e-6 ;;
    --model.lang-backbone-lr=1e-6) ARGS[$i]=--model.lang-backbone-lr=3e-7 ;;
  esac
done
for a in --train.learning_rate=3e-5 --model.mm-projector-lr=3e-5 --model.vision-tower-lr=3e-6 --model.lang-backbone-lr=3e-7 \\
         --train.max_training_steps=2000 --train.warmup_steps=100 --train.checkpointing_steps=1000; do
  printf '%s\\n' "${ARGS[@]}" | grep -qx -- "$a" || { echo "continuation arg not applied: $a"; exit 7; }
done
''')
    f.write_text(s); print("PSI_PATCHED")

# 3. queue
q = G / "relay/queue.txt"
s = q.read_text()
if "groot_cont_b512_green2.sh" not in s:
    backup(q)
    L = s.splitlines()
    items = [i for i, l in enumerate(L) if l.strip() and not l.lstrip().startswith("#")]
    cur = items[53]
    assert L[cur].endswith("hb_dit4dit/dit4dit_native_basket.sh"), L[cur]
    pos = [int((G / f"relay/pos-node-{n}").read_text()) for n in range(4)]
    assert pos == [53] * 4, pos
    i54 = items[54]
    assert L[i54].endswith("hb_groot/groot_cont_pair.sh"), L[i54]
    L[i54] = L[i54].replace("hb_groot/groot_cont_pair.sh", "hb_groot/groot_cont_b512_green2.sh")
    L.insert(i54, "# 2026-11-14 16:xx user: item 54 changed: nodes 0,1 GR00T b512 basket continuation 2000 steps (peak lr 3e-5 = 0.3x); "
                  "b256 continuation dropped; nodes 2,3 GR00T B7 green v2 (120 ep) 2x8x32 no accumulation. Psi-Zero continuation 2000 steps, lr x0.3. "
                  "DiT4DiT basket (item 53) stopped; every DiT4DiT item moved right before the ACT pool")
    d4d = []
    for i, l in enumerate(L):
        if i > cur + 1 and l.startswith("cmd ") and "/hb_dit4dit/" in l:
            d4d.append(l)
            L[i] = "# moved before the ACT pool 2026-11-14 user: " + l
    act = [i for i, l in enumerate(L) if l.startswith("cmd ") and l.endswith("hb_act/act_pool256.sh")]
    assert len(act) == 1
    basket = L[cur]
    new = ["# 2026-11-14 user: every DiT4DiT run here, right before the ACT pool (basket re-run from scratch: the 11-14 run was stopped at step ~4300 without a checkpoint)",
           basket] + d4d
    L[act[0]:act[0]] = new
    q.write_text("\n".join(L) + "\n")
    print("QUEUE_EDITED d4d moved:", [l.rsplit("/", 1)[1] for l in [basket] + d4d])

# 4. auto-upload
f = P / "hf-sidecar-tools-20261110/hb_autoupload.py"
s = f.read_text()
if "collect_groot2x32" not in s:
    backup(f)
    old = '"grootcontA", "grootcontB", "psi0cont"):'
    assert s.count(old) == 1
    s = s.replace(old, '"grootcontA", "grootcontB", "psi0cont", "groot2x32"):')
    add = '''
# 2026-11-14 16:xx user: continuation 2000 steps with the peak lr cut to 0.3x; b256 continuation dropped;
# GR00T B7 green v2 (HF b7-green-clothes-hamper @c12757e, 120 episodes) 2 nodes x 8 x 32, no accumulation.
GREENV2 = ("humanoid-benchmark/b7-green-clothes-hamper @ c12757e726a7005eafa50c093b6854200ccfe681 "
           "(v2 at the repo root: 120 episodes, 106,041 frames)")
SUBDIR.update({("groot2x32", "b7green"): "b512-datav2"})
REPO_OF.update(groot2x32="groot")
MODEL_TEXT.update(groot2x32=MODEL_TEXT["groot"])
CODE_DIR.update(groot2x32="hb_groot")
_collect_grootcont_v1 = collect_grootcont


def collect_grootcont(run_name, src_label):
    c = _collect_grootcont_v1(run_name, src_label)
    if c is None:
        return None
    plan = rd(G / "groot-runs-cont" / run_name / "production-complete.json")
    c["proto"].update(lr=plan.get("learning_rate"), lr_schedule="linear warmup 5 % (100 steps) to the peak, cosine to 0",
                      total_steps=plan["max_steps"], num_gpus=plan["world_size"], num_nodes=plan.get("num_nodes"),
                      continuation="weights only: fresh AdamW state; warmup 5 % to a reduced peak lr 3e-5 (0.3 x the "
                                   "original 1e-4), cosine to 0 over 2000 steps; the source checkpoint's normalization "
                                   "statistics (statistics.json) are kept")
    return c


_collect_psi0cont_v1 = collect_psi0cont


def collect_psi0cont(task):
    c = _collect_psi0cont_v1(task)
    if c is None:
        return None
    dec = rd(G / "psi0-runs" / "basketv2" / "cont-aligned" / "decision.json")
    c["proto"].update(learning_rates=dec.get("learning_rates"),
                      continuation="weights only: fresh optimizer; warmup 100 steps to a reduced peak = 0.3 x every original "
                                   "learning rate (action header / mm projector 3e-5, vision tower 3e-6, language backbone "
                                   "3e-7), cosine to 0 over 2000 steps; normalization statistics of the source run "
                                   "(psi0-data/basket/meta/stats_psi0.json) are kept")
    return c


def collect_groot2x32(task):
    run = G / "groot-runs-2x32" / "b7greenv2"
    if not (run / "production-complete.json").is_file():
        return None
    plan = rd(run / "production-complete.json")
    c = collect_groot_from(run, dict(plan, save_steps=plan["save_list"][0]))
    keep = set(c["eps"][-1]["files"])
    c["eps"] = [dict(epoch=None, step=st, name=f"step-{st:06d}",
                     files={k: run / "production" / f"checkpoint-{st}" / k for k in keep
                            if (run / "production" / f"checkpoint-{st}" / k).is_file()}) for st in plan["save_list"]]
    c["proto"].update(epochs=None, epochs_equivalent=plan.get("epochs_equivalent"), recipe=plan.get("recipe"),
                      save_steps=plan["save_list"], gradient_accumulation_steps=plan.get("gradient_accumulation_steps"),
                      num_nodes=plan.get("num_nodes"), training_data=GREENV2, frames=plan.get("frames"),
                      trainable="all modules (tune_llm, tune_visual, projector, diffusion action head, VLLN)")
    return c


COLLECT.update(grootcontA=lambda t: collect_grootcont("from-b512", "b512"), psi0cont=collect_psi0cont,
               groot2x32=collect_groot2x32)
COLLECT.pop("grootcontB", None)

'''
    anchor = "\ndef main():"
    assert s.count(anchor) == 1
    s = s.replace(anchor, add + anchor)
    compile(s, str(f), "exec")
    f.write_text(s)
    print("AU_PATCHED")
jf = P / "hf-autoupload/jobs.json"
if not jf.is_file():
    jf = one = None
    for c in (P / "hf-sidecar-tools-20261110").rglob("jobs.json"):
        jf = c
print("JOBS_FILE", jf)
jobs = json.loads(jf.read_text())
backup(jf)
jobs = [j for j in jobs if j != {"model": "grootcontB", "task": "basket"}]
if {"model": "groot2x32", "task": "b7green"} not in jobs:
    jobs.append({"model": "groot2x32", "task": "b7green"})
jf.write_text(json.dumps(jobs, indent=1) + "\n")
print("JOBS", len(jobs))
