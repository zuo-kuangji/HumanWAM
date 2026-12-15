import shutil, sys
# 2026-11-29: register a15v3 (H2, as a17cr4) and c6v2 (G1, commanded hands = layout g1cmd) in the in-loop MSE, Psi-Zero,
# GR00T (a15v3 only: the GR00T / FastWAM G1 views have no commanded-hand layout yet) and hb_args task tables.
G = sys.argv[1]
SUF = '.bak-newtask-20261129'
A15 = 'a15-hitting-nail-v3-139187e'; C6 = 'c6-bathroom-door-fetch-v2-4d1182b'
CA = '  # 2026-11-29 user: tail task a15v3 (HF a15-hitting-nail @139187e6, 3-factor stall trim, all 150 episodes, head + chest)\n'
CC = '  # 2026-11-29 user: tail task c6v2 (HF c6-bathroom-door-fetch-expert-v1 @4d1182b2, 3-factor stall trim, commanded hands)\n'


def edit(path, fn):
    s = open(path).read()
    if '"a15v3"' in s:
        print('already', path); return
    shutil.copy2(path, path + SUF); n = fn(s); assert n != s, path
    open(path, 'w').write(n); print('registered', path)


def after(s, start, text):
    assert s.count('\n' + start) == 1, (start, s.count('\n' + start))
    i = s.index('\n' + start) + 1; j = s.index('\n', i) + 1
    return s[:j] + text + s[j:]


def one(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)


edit(G + '/eval-action-mse/hb_eval_common.py', lambda s: after(after(s, '    "a17cr4": (P / ', f'    "a15v3": (P / "{A15}/data", None, "h2"),{CA}'),
                                                                '    "a10v3c": (P / ', f'    "c6v2": (P / "{C6}/data", None, "g1cmd"),{CC}'))


def psi(s):
    s = after(s, '    "a17cr4": (P / ', f'    "a15v3": (P / "{A15}/data", None, "h2"),{CA}')
    s = after(s, '    "b5c": (P / ', f'    "c6v2": (P / "{C6}/data", None, "g1"),{CC}')
    return one(s, 'LAYOUT_OF = {"b5c": "g1cmd"}', 'LAYOUT_OF = {"b5c": "g1cmd", "c6v2": "g1cmd"}')


edit(G + '/hb_psi0/prepare_data.py', psi)


def groot(s):
    s = after(s, '    "a19": (P / "a19-screw-bottle-cr', f'    "a15v3": (P / "{A15}/data", None),{CA}')
    s = one(s, '"a19": "h2_body31_hand44_h16.py"', '"a19": "h2_body31_hand44_h16.py", "a15v3": "h2_body31_hand44_h16.py"')
    return one(s, '"a14cr5": ("head", "chest")}', '"a14cr5": ("head", "chest"), "a15v3": ("head", "chest")}')


edit(G + '/hb_groot/prepare_groot_data.py', groot)
edit(G + '/hb_psi0/hb_args.py', lambda s: one(s, '"b5c")', '"b5c", "a15v3", "c6v2")'))
print('REGISTER_OK')
