import re, shutil, sys
# 2026-11-28: register the new task keys (a15, a19) next to a17cr4 in the in-loop MSE, Psi-Zero and GR00T task tables.
G, tasks = sys.argv[1], sys.argv[2]
T = [l.split() for l in open(tasks) if l.strip()]
SUF = '.bak-newtask-20261128'


def edit(path, fn):
    s = open(path).read()
    if all('"%s"' % t[0] in s for t in T):
        print('already', path); return
    shutil.copy2(path, path + SUF); n = fn(s); assert n != s, path; open(path, 'w').write(n); print('registered', path)


def after_line(s, key, mk):
    i = s.index('    "%s": (P / ' % key); j = s.index('\n', i) + 1
    return s[:j] + ''.join(mk(t) for t in T) + s[j:]


cm = lambda t: '  # 2026-11-28 user: new task %s (HF %s @%s, A29 three-frame trim, all episodes)\n' % (t[0], t[1], t[2])
edit(G + '/eval-action-mse/hb_eval_common.py',
     lambda s: after_line(s, 'a17cr4', lambda t: '    "%s": (P / "%s/data", None, "h2"),%s' % (t[0], t[3], cm(t))))
edit(G + '/hb_psi0/prepare_data.py',
     lambda s: after_line(s, 'a17cr4', lambda t: '    "%s": (P / "%s/data", None, "h2"),%s' % (t[0], t[3], cm(t))))


def groot(s):
    s = after_line(s, 'a17cr4', lambda t: '    "%s": (P / "%s/data", None),%s' % (t[0], t[3], cm(t)))
    for pat in (r'"a17cr4": "[^"]*"', r'"a17cr4": \([^)]*\)'):  # CONFIG (h2_body31_hand44_h16.py) and CAMS (head, chest)
        m = re.search(pat, s); v = m.group(0)[len('"a17cr4": '):]
        s = s[:m.end()] + ''.join(', "%s": %s' % (t[0], v) for t in T) + s[m.end():]
    return s


edit(G + '/hb_groot/prepare_groot_data.py', groot)


def args(s):
    i = s.index('TASKS = ('); j = s.index('"a18cr4"', i) + len('"a18cr4"')
    return s[:j] + ''.join(', "%s"' % t[0] for t in T) + s[j:]


edit(G + '/hb_psi0/hb_args.py', args)
print('REGISTER_OK')
