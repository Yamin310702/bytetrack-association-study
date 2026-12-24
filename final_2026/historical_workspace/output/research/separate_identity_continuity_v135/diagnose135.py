"""Describe the completed fixed experiment; no setting changes."""
import common135 as c
import csv,json,collections
import numpy as np
def main():
 p=c.verify();equal=[]
 for seq in p['scenes']:
  a=json.loads((c.OUT/'actions/split_targets'/f'{seq}.json').read_text());b=json.loads((c.OUT/'actions/continuity_only'/f'{seq}.json').read_text())
  for seed in p['seeds']:
   paths=[c.OUT/'tracking/train/MOT17/trackers'/f'{m}_s{seed}'/'data'/f'{seq}.txt' for m in p['modes']];assert c.sha(paths[0])==c.sha(paths[1]);aa={(r['frame'],r['new_ID'],r['old_ID']) for r in a['actions'] if r['seed']==seed};bb={(r['frame'],r['new_ID'],r['old_ID']) for r in b['actions'] if r['seed']==seed};assert aa==bb;equal.append(dict(scene=seq,seed=seed,prediction_files_byte_exact=True,relink_action_sets_equal=True))
 h=list(csv.DictReader(open(c.OUT/'training_history.csv')));training=[]
 for seed in p['seeds']:
  rows=[r for r in h if int(r['seed'])==seed and r['mode']=='split_targets'];training.append(dict(seed=seed,mean_identity_loss_update1=float(np.mean([float(r['identity_loss']) for r in rows if r['update']=='1'])),mean_identity_loss_update60=float(np.mean([float(r['identity_loss']) for r in rows if r['update']=='60']))))
 rr=list(csv.DictReader(open(c.OUT/'candidate_scores.csv')));calibration=[]
 for seed in p['seeds']:
  a=[r for r in rr if r['mode']=='split_targets' and int(r['seed'])==seed];ctrl={(r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in rr if r['mode']=='continuity_only' and int(r['seed'])==seed};d=[float(r['adjusted_advantage'])-float(ctrl[r['scene'],r['frame'],r['new_ID'],r['old_ID']]['adjusted_advantage']) for r in a];calibration.append(dict(seed=seed,eligible_scored_edges=len(a),mean_absolute_advantage_change=float(np.mean(np.abs(d))),maximum_absolute_advantage_change=float(np.max(np.abs(d))),candidate_advantage_sign_changes=sum((float(r['adjusted_advantage'])>0)!=(float(ctrl[r['scene'],r['frame'],r['new_ID'],r['old_ID']]['adjusted_advantage'])>0) for r in a)))
 c.save(c.OUT/'diagnosis.json',dict(split_vs_control_equal=equal,identity_training_losses=training,score_changes=calibration,identity_head_added_tracking_improvement=False,no_causal_claim_from_loss_decrease=True))
 print(json.dumps(dict(training=training,score_changes=calibration,exact_output_pairs=len(equal)),indent=2))
if __name__=='__main__':main()
