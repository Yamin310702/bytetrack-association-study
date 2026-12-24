"""Derived GT-free gate audit. Does not alter the collected stage decisions."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def annotate(c):
    d=c['descriptor'];source=np.asarray(d['source_box']);normal=np.asarray(d['previous_boxes']);scale=(normal[2:]-normal[:2])/(source[2:]-source[:2]);offset=normal[:2]-source[:2]*scale
    pred=np.asarray(c['prediction'])*np.tile(scale,2)+np.tile(offset,2);boxes=np.asarray(c['candidate_boxes']).reshape(-1,4)
    area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1);pa=np.maximum(pred[2:]-pred[:2],0).prod();inter=np.maximum(np.minimum(pred[2:],boxes[:,2:])-np.maximum(pred[:2],boxes[:,:2]),0).prod(1);ov=inter/np.maximum(pa+area-inter,1e-12)
    allowed=[c['candidate_indices'][j] for j in np.flatnonzero(ov>=c['minimum_IoU'])]
    c['eligible_candidate_indices']=allowed;c['positive_gate_eligible']=bool(set(allowed)&set(c['positive_indices']))
    c['missed_positive_reason']=('global_assignment_competition' if c['positive_gate_eligible'] else 'IoU_gate_blocked') if c['outcome']=='missed_positive' else None
    c['nonempty_no_match']=c['target_kind']=='no_match' and len(boxes)>0
    c['actionable_no_match']=c['target_kind']=='no_match' and len(allowed)>0
    return c

def main():
    import hashlib
    for scene in json.loads((OUT/'plan.json').read_text())['train_scenes']:
        p=OUT/scene/'cases.jsonl';raw=p.with_name('cases_raw.jsonl')
        if not raw.exists():p.rename(raw)
        active=0;nonempty=0;gate=0;competition=0
        with p.open('w') as out:
            for line in raw.open():
                c=annotate(json.loads(line));active+=c['actionable_no_match'];nonempty+=c['nonempty_no_match'];gate+=c['missed_positive_reason']=='IoU_gate_blocked';competition+=c['missed_positive_reason']=='global_assignment_competition';out.write(json.dumps(c)+'\n')
        mp=OUT/scene/'complete.json';m=json.loads(mp.read_text());m.update(raw_cases_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),cases_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),actionable_no_match=active,nonempty_no_match=nonempty,missed_positive_gate_blocked=gate,missed_positive_competition=competition,geometry_audit_added_after_rollout=True);mp.write_text(json.dumps(m,indent=2))
        print(scene,'gate blocked',gate,'competition',competition,'no-match with eligible rivals',active)
if __name__=='__main__':main()
