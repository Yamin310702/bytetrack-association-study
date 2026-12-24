"""Read-only inference on fixed validation contexts. No fitting/calibration/threshold search."""
import boot as b
import torch,numpy as np,pickle,json
from net import load
def main():
 b.verify();b.v77.numpy_compat();torch.set_num_threads(1);examples=pickle.load((b.V77/'results/examples.pkl').open('rb'));labels={r['case']:r for r in json.loads((b.V76/'results/labels.json').read_text())};validation=[r for r in examples if r['phase']=='selection'];assert len(validation)==269;plan=json.loads((b.OUT/'plan.json').read_text());rows=[];checks=[]
 for e in plan['checkpoints']:
  model,meta=load(e['path']);dim=len(model.mean);x=torch.tensor(np.stack([r['features'][:dim] for r in validation]));before={k:v.clone() for k,v in model.state_dict().items()}
  with torch.no_grad():ss=model(x).sigmoid().numpy()
  assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items());assert b.sha(e['path'])==e['sha256']
  for r,s in zip(validation,ss):
   l=labels[r['case']];safe=l['safe_label'];risk=l['risk_label'];src=l.get('source_GT');target=l.get('target_GT');group='safe_outcome' if safe==1 else 'known_defer_risk' if risk==1 else 'other_no_full_benefit' if safe==0 else 'unknown';semantic='unknown_or_ambiguous' if src is None or target is None else 'same_current_person' if src==target else 'different_current_person';rows.append(dict(arm=e['arm'],model_seed=e['seed'],checkpoint=e['kind'],epoch=meta.get('selected_epoch',meta.get('epoch')),case=r['case'],data_seed=r['seed'],sequence=r['sequence'],frame=r['frame'],safe_label=safe,risk_label=risk,group=group,semantic=semantic,safe_score=float(s[0]),risk_score=float(s[1]),joint_margin=float(min(s[0]-.8,.2-s[1])),accepted=bool(s[0]>=.8 and s[1]<=.2)))
  if e['arm']!='V76' and e['kind'] in ['selected','minimum_BCE']:
   archived=b.read(b.V77/'results/models'/e['arm']/f"s{e['seed']}"/'validation_predictions.csv');kind='selected' if e['kind']=='selected' else 'diagnostic_min_BCE';old={r['case']:r for r in archived if r['checkpoint']==kind};subset=[r for r in rows if r['arm']==e['arm'] and r['model_seed']==e['seed'] and r['checkpoint']==e['kind'] and r['case'] in old];assert len(subset)==258
   for r in subset:assert abs(r['safe_score']-float(old[r['case']]['safe_score']))<2e-6 and abs(r['risk_score']-float(old[r['case']]['risk_score']))<2e-6
  checks.append(dict(arm=e['arm'],seed=e['seed'],checkpoint=e['kind'],validation_contexts=269,model_weights_unchanged=True,archived_scores_match=True));print('SCORED',e['arm'],e['seed'],e['kind'],flush=True)
 b.write(b.OUT/'validation_scores.csv',rows);b.save(b.OUT/'score_checks.json',checks);b.verify()
if __name__=='__main__':main()
