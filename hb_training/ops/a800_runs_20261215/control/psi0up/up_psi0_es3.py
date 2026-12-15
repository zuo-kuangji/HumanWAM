"""2026-12-12 hb训练部署 (fork): up_psi0_es2.py + the H2 tasks a16t / a19t (early-stopped runs; kept = <root>/best or a saved ckpt).
Patches in memory only. Usage: <psi0 python> -I up_psi0_es3.py <task> [--dry]"""
from pathlib import Path
D = Path(__file__).parent
src = (D / 'up_psi0_es2.py').read_text()
tail = "exec(compile(S, 'up_psi0_es.py+es2', 'exec'))"
assert src.count(tail) == 1
ns = {'__file__': str(D / 'up_psi0_es2.py')}
exec(src.replace(tail, ''), ns)
S, T = ns['S'], ns['T']
H2 = 'H2: action.hb75 = body_target 31 + Sharpa hand targets 44 (same layout as the other H2 Psi-Zero runs)'
x = "JOBS = {\n"
assert S.count(x) == 1
S = S.replace(x, x
  + f"    'a16t': ('a16-drive-screw', 'b512-cmd', 'A16 drive screw (H2)', 'humanoid-benchmark/a16-drive-screw @f88436ff ({T})', {H2!r}),\n"
  + f"    'a19t': ('a19-screw-bottle', 'b512-cmd', 'A19 screw bottle (H2)', 'humanoid-benchmark/a19-screw-bottle @99d7abe0 ({T})', {H2!r}),\n")
exec(compile(S, 'up_psi0_es.py+es3', 'exec'))
