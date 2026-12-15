"""2026-12-12 hb训练部署 (fork): up_psi0_notion2.py + the H2 tasks a16t / a19t (runs trained to the end, no early stop).
Patches in memory only. Usage: <psi0 python> -I up_psi0_notion3.py <task> [--dry]"""
from pathlib import Path
D = Path(__file__).parent
src = (D / 'up_psi0_notion2.py').read_text()
tail = "exec(compile(S, 'up_psi0_notion.py+notion2', 'exec'))"
assert src.count(tail) == 1
ns = {'__file__': str(D / 'up_psi0_notion2.py')}
exec(src.replace(tail, ''), ns)
S, T = ns['S'], ns['T']
H2 = 'H2: action.hb75 = body_target 31 + Sharpa hand targets 44 (same layout as the other H2 Psi-Zero runs)'
a = "    'a10v3c': ('a10-trolley-push-v3',"
R = [
 (a, f"    'a16t': ('a16-drive-screw', 'b512-cmd', 'A16 drive screw (H2)', 'humanoid-benchmark/a16-drive-screw @f88436ff ({T})'),\n"
     f"    'a19t': ('a19-screw-bottle', 'b512-cmd', 'A19 screw bottle (H2)', 'humanoid-benchmark/a19-screw-bottle @99d7abe0 ({T})'),\n" + a),
 ("hands='commanded (teleop.inspire_*_hand_cmd, layout g1cmd), rule 2026-11-27',",
  f"hands=({H2!r} if dec.get('robot') == 'h2' else 'commanded (teleop.inspire_*_hand_cmd, layout g1cmd), rule 2026-11-27'), robot=dec.get('robot'),"),
 ("(commanded hands, {last} steps)", "({last} steps)"),
]
for x, y in R:
    assert S.count(x) == 1, x
    S = S.replace(x, y)
exec(compile(S, 'up_psi0_notion.py+notion3', 'exec'))
