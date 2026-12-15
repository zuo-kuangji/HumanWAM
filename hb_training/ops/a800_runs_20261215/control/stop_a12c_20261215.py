import json,time,glob
from pathlib import Path
G=Path('/mnt/nas/cross/Team/RobotAgent/Personal/baijiaqi/humanoid-benchmark-work/preflight-20261104T1648Z/policies-20261109')
n='fastwam-a12c-nv2'; D=G/'control/earlystop'
r=[x for x in json.load(open(D/'runs.json')) if x['name']==n][0]; R=Path(r['root'])
if (R/'early_stop.json').exists() or (D/f'{n}.stopped').exists(): print('already stopped by the rule'); raise SystemExit
s=[]
for l in open(R/r['jsonl']):
    try: d=json.loads(l); s.append((int(d['step']),float(d['nmse'])))
    except Exception: pass
ev=dict(s); b=json.load(open(R/'best/hb_best.json'))
rid='kill-manual-'+n+'-'+time.strftime('%Y%m%dT%H%MZ',time.gmtime())
post=[x for x in s if x[0]>r['warmup_steps']]; m=min(post,key=lambda x:x[1])
rec=dict(rule='MANUAL STOP, not the early-stop rule: user 2026-12-15, all A800 nodes released to colleagues for a week',manual=True,run=n,model=r['model'],
 stopped_at_step=s[-1][0],planned_steps=26000,best_eval=dict(step=m[0],nmse=m[1]),evaluations_since_best=sum(x[0]>m[0] for x in s),
 checkpoints=[dict(step=16000,path=str(R/'out/checkpoints/state/step_016000'),nmse=ev.get(16000),eval_step=16000)],
 kept=dict(step=int(b['step']),path=str(R/'best'),nmse=float(b['nmse']),eval_step=int(b['step']),best=True),kill_request=rid,
 utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),curve=[dict(step=a,nmse=c) for a,c in s])
(D/f'{n}.stopped').write_text(json.dumps(rec,indent=1)); (G/'control'/f'{rid}.req').write_text(r['kill_regex']+'\n')
(R/'early_stop.json').write_text(json.dumps(rec,indent=1)); print(rid,s[-1],m,b)
