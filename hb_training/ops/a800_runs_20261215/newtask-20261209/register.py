import re, shutil, sys
# 2026-12-09 user: GR00T -> Psi-Zero -> FastWAM on every new HF dataset with the 3-factor stall trim that was never trained.
# Registers the new task keys (G1 commanded hands: *c, H2 Sharpa head+chest: *t) in the in-loop MSE, Psi-Zero, GR00T and hb_args.
G = sys.argv[1]; SUF = '.bak-newtask-20261209'
G1 = {'a12c': ('a12-parcel-through-bedroom-door-9b5c20c', 'a12-parcel-through-bedroom-door @9b5c20c9'),
      'a4c': ('a4-garment-off-rack-v1-a9fc974', 'a4-garment-off-rack-expert-v1 @a9fc974d'),
      'a28c': ('a28-cabinet-to-window-table-30hz-9fd6b15', 'a28-cabinet-to-window-table-30hz @9fd6b15e'),
      'b17c': ('b17-tray-carry-bar-v2-9c2b29b', 'b17-tray-carry-bar-expert-v2 @9c2b29b5')}
H2 = {'a16t': ('a16-drive-screw-f88436f', 'a16-drive-screw @f88436ff'),
      'a19t': ('a19-screw-bottle-99d7abe', 'a19-screw-bottle @99d7abe0')}
CM = '  # 2026-12-09 user: new task, HF %s, 3-factor stall trim, all episodes%s\n'


def lines(prof3, g1prof):
    s = ''
    for k, (d, h) in G1.items():
        s += f'    "{k}": (P / "{d}/data", None{g1prof}),' + CM % (h, ', commanded hands (g1cmd)')
    return s


def h2lines(prof3):
    return ''.join(f'    "{k}": (P / "{d}/data", None{prof3}),' + CM % (h, ', head + chest') for k, (d, h) in H2.items())


def edit(path, fn):
    s = open(path).read()
    if '"a12c"' in s:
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


ALL = list(G1) + list(H2)
edit(G + '/eval-action-mse/hb_eval_common.py',
     lambda s: after(after(s, '    "c6v2": (P / ', lines(None, ', "g1cmd"')), '    "a15v3": (P / ', h2lines(', "h2"')))


def psi(s):
    s = after(after(s, '    "c6v2": (P / ', lines(None, ', "g1"')), '    "a15v3": (P / ', h2lines(', "h2"'))
    return one(s, 'LAYOUT_OF = {"b5c": "g1cmd"', 'LAYOUT_OF = {' + ''.join(f'"{k}": "g1cmd", ' for k in G1) + '"b5c": "g1cmd"')


edit(G + '/hb_psi0/prepare_data.py', psi)


def groot(s):
    s = after(after(s, '    "c6v2": (P / ', lines(None, '')), '    "a15v3": (P / ', h2lines(''))
    s = one(s, '"a15v3": "h2_body31_hand44_h16.py"', '"a15v3": "h2_body31_hand44_h16.py", ' + ', '.join(f'"{k}": "h2_body31_hand44_h16.py"' for k in H2))
    s = one(s, '"a15v3": ("head", "chest")}', '"a15v3": ("head", "chest"), ' + ', '.join(f'"{k}": ("head", "chest")' for k in H2) + '}')
    return one(s, 'CMD_HANDS = {"b6v7c", "b7gv3c", "c6v2"}', 'CMD_HANDS = {"b6v7c", "b7gv3c", "c6v2", ' + ', '.join(f'"{k}"' for k in G1) + '}')


edit(G + '/hb_groot/prepare_groot_data.py', groot)
edit(G + '/hb_groot/verify_groot_cpu.py', lambda s: one(s, '"a19", "a15v3"):', '"a19", "a15v3", ' + ', '.join(f'"{k}"' for k in H2) + '):'))


def args(s):
    m = re.search(r'\nTASKS = \((.*)\)\n', s)
    assert m and '"a12c"' not in m.group(1)
    return s[:m.end(1)] + ''.join(f', "{k}"' for k in ALL) + s[m.end(1):]


edit(G + '/hb_psi0/hb_args.py', args)
print('REGISTER_OK')
