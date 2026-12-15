"""2026-11-28 FM-DiT v1 58000-base plan: eval-action-mse task keys with commanded hands (layout g1cmd)."""
import shutil, sys
p = sys.argv[1] + '/eval-action-mse/hb_eval_common.py'
s = open(p).read()
new = {
    'b6v7c': ('b6-pedal-bin-v7-64e19a4/data', 'B6 v7 three-factor stall trim (HF b6-pedal-bin @64e19a4d), 542 ep'),
    'b7bv2c': ('b7-black-clothes-hamper-v2-c1ed7a8/data', 'B7 black v2 three-factor stall trim (HF @c1ed7a83), 107 ep'),
    'b8c': ('b8-table-wipe-v1-3b2e618/data', 'B8 / A23 table wipe (HF b8-table-wipe-expert-v1 @3b2e618)'),
    'a10v3c': ('a10-trolley-push-v3-6e410c5/data', 'A10 trolley push v3 (@6e410c5), 148 ep'),
}
add = [k for k in new if f'"{k}":' not in s]
if not add:
    print('keys already registered'); sys.exit(0)
lines = s.split('\n')
i = next(n for n, l in enumerate(lines) if l.lstrip().startswith('"b7gv3c":'))
ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
ins = [f'{ind}# 2026-11-28 FM-DiT v1 58000-base plan: commanded hands (layout g1cmd)']
ins += [f'{ind}"{k}": (P / "{new[k][0]}", None, "g1cmd"),  # {new[k][1]}' for k in add]
shutil.copy2(p, p + '.bak-fd58-20261128')
lines[i + 1:i + 1] = ins
open(p, 'w').write('\n'.join(lines))
print('registered', add)
