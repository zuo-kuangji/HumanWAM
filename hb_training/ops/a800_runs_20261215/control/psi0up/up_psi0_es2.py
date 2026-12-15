"""2026-12-11 hb训练部署: up_psi0_es.py for the new 3-factor-trimmed G1 tasks (user 12-09) and C6 v2 whose early stop kept best/.
Patches up_psi0_es.py in memory (JOBS + accept es.kept = <root>/best) and runs it. Usage: <psi0 python> -I up_psi0_es2.py <task> [--dry]"""
from pathlib import Path
S = (Path(__file__).parent / 'up_psi0_es.py').read_text()
H = "'commanded (teleop.inspire_*_hand_cmd, layout g1cmd), rule 2026-11-27'"
T = "3-factor stall trim, all episodes"
R = [
 ("JOBS = {\n", "JOBS = {\n"
  f"    'a12c': ('a12-parcel-through-bedroom-door', 'b512-cmd', 'A12 parcel through bedroom door', 'humanoid-benchmark/a12-parcel-through-bedroom-door @9b5c20c9 ({T})', {H}),\n"
  f"    'a28c': ('a28-cabinet-to-window-table-30hz', 'b512-cmd', 'A28 cabinet to window table', 'humanoid-benchmark/a28-cabinet-to-window-table-30hz @9fd6b15e ({T})', {H}),\n"
  f"    'a4c': ('a4-garment-off-rack-expert-v1', 'b512-cmd', 'A4 garment off rack', 'humanoid-benchmark/a4-garment-off-rack-expert-v1 @a9fc974d ({T})', {H}),\n"
  f"    'c6v2': ('c6-bathroom-door-fetch', 'b512-v2-cmd', 'C6 bathroom door fetch', 'humanoid-benchmark/c6-bathroom-door-fetch-expert-v1 @4d1182b2 (v2, {T})', {H}),\n"
  f"    'b17c': ('b17-tray-carry-bar-expert-v2', 'b512-cmd', 'B17 tray carry bar', 'humanoid-benchmark/b17-tray-carry-bar-expert-v2 @9c2b29b5 ({T})', {H}),\n"),
 ("    assert Path(es['kept']['path']) == run / 'checkpoints' / f'ckpt_{kept}', es['kept']\n",
  "    kp = Path(es['kept']['path']); kw = kp / 'model.safetensors'\n"
  "    assert kp in (run / 'checkpoints' / f'ckpt_{kept}', root / 'best') and kw.is_file(), es['kept']\n"),
 ("nMSE of the nearest evaluation)'\n",
  "nMSE of the nearest evaluation)'\n"
  "    if kp == root / 'best':\n"
  "        kwhy = 'best: lowest in-training nMSE after half of the planned steps (best/ copy at that exact evaluation step), kept by the early stop'\n"),
 ("picks[kept] = (kwhy, run / 'checkpoints' / f'ckpt_{kept}' / 'model.safetensors')", "picks[kept] = (kwhy, kw)"),
 ("(no save-override for this task)", "(plus best/ after half of the steps when the run keeps one)"),
]
for a, b in R:
    assert S.count(a) == 1, a
    S = S.replace(a, b)
exec(compile(S, 'up_psi0_es.py+es2', 'exec'))
