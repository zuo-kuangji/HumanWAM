import sys
p, t = sys.argv[1:3]; s = open(p).read(); anchor = '    "a14cr3":'; i = s.index(anchor); j = s.index('\n', i) + 1
add = '    # 2026-11-27 user: newest trim (A29 stationary / pause trim) versions; every model retrains on them\n'
for l in open(t):
    k, r, v, d, rb = l.split()[:5]
    add += f'    "{k}": (P / "{d}/data", None, "{rb}"),  # HF {r} @{v}\n'
open(p, 'w').write(s[:j] + add + s[j:]); print('registered')
