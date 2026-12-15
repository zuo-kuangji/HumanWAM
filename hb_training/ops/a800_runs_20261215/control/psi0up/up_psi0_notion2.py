"""2026-12-11 hb训练部署: up_psi0_notion.py for the new 3-factor-trimmed tasks (user 12-09) that trained to the end (no early stop).
Patches JOBS in memory and runs it. Usage: <psi0 python> -I up_psi0_notion2.py <task> [--dry]"""
from pathlib import Path
S = (Path(__file__).parent / 'up_psi0_notion.py').read_text()
T = '3-factor stall trim, all episodes'
a = "    'a10v3c': ('a10-trolley-push-v3',"
b = (f"    'a4c': ('a4-garment-off-rack-expert-v1', 'b512-cmd', 'A4 garment off rack', 'humanoid-benchmark/a4-garment-off-rack-expert-v1 @a9fc974d ({T})'),\n"
     f"    'a28c': ('a28-cabinet-to-window-table-30hz', 'b512-cmd', 'A28 cabinet to window table', 'humanoid-benchmark/a28-cabinet-to-window-table-30hz @9fd6b15e ({T})'),\n"
     f"    'b17c': ('b17-tray-carry-bar-expert-v2', 'b512-cmd', 'B17 tray carry bar', 'humanoid-benchmark/b17-tray-carry-bar-expert-v2 @9c2b29b5 ({T})'),\n" + a)
assert S.count(a) == 1
S = S.replace(a, b)
exec(compile(S, 'up_psi0_notion.py+notion2', 'exec'))
