from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'three_tracker_comparison_v93'));import common93 as a
save=a.save;write=a.write;sha=a.sha;module=a.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=a.verify();v91=a.a.OUT;d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objective='Audit V82 extra native IDSW vs official ByteTrack; identify safe, recall-preserving improvement mechanisms.',excluded=['dancetrack0016','dancetrack0020'],scenes=q['scenes'],prefix_end=q['prefix_end'],train_end=q['train_end'],cache=q['cache'],V93_plan_sha256=sha(a.OUT/'plan.json'),native_matches=str(a.OUT/'tracking/internal/CLEAR_matches.csv'),native_matches_sha256=sha(a.OUT/'tracking/internal/CLEAR_matches.csv'),prefix_matches=str(v91/'tracking/prefix/CLEAR_matches.csv'),prefix_matches_sha256=sha(v91/'tracking/prefix/CLEAR_matches.csv'),traces={s:dict(path=str(v91/'traces'/f'{s}.pkl.gz'),sha256=sha(v91/'traces'/f'{s}.pkl.gz')) for s in q['scenes']},audit='GT used offline only. Extra events compare exact(scene,GT,frame), not raw track IDs. Distinguish official missing, first match, own earlier/later switch and stable ID. Reconstruct actual prior source and new source histories; gates, score, high/low/recovery/confirmation and TTL; preserve unknown crop ownership. Separate per-frame event from initial identity handoff and from native assignment conflict. Same-state counterfactuals diagnostic only.',next_step='After audit, one separately frozen GT-free pilot may be calibrated on training parts ONLY (04<=367,05<=292,11<=315) with FN<=V82,IDF1>=V82 safety constraints. Lock settings before internal419frame evaluation; all are reused development data, not independent validation. A safe improvement is not guaranteed. No new detector extraction or training requested.',code={x.name:sha(x) for x in H.glob('*.py') if x.name in ['common94.py','audit94.py']})
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_audit=True));return d

def verify():
 p=json.loads((OUT/'plan.json').read_text());a.verify();assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==p['V93_plan_sha256'];assert sha(p['native_matches'])==p['native_matches_sha256'] and sha(p['prefix_matches'])==p['prefix_matches_sha256']
 for x in p['traces'].values():assert sha(x['path'])==x['sha256']
 for f,h in p['code'].items():assert sha(H/f)==h
 assert all('dancetrack' not in x['path'].lower() for x in p['cache']);return p
