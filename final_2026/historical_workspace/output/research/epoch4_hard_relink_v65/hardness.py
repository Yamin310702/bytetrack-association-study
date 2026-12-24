"""Offline diagnostic: which known negatives actually confuse the frozen ranker? No filtering."""
import common as c
import json,collections
import numpy as np,torch
from network import load,scorer
def main():
 p=c.prepare();c.lock_code('hardness',['hardness.py']);torch.set_num_threads(1);inventory=json.loads((c.OUT/'inventory.json').read_text());audit=json.loads((c.OUT/'query_audit.json').read_text());models={r['seed']:scorer(load(r['path'])[0]) for r in p['rank_models']};details=[];totals={}
 for e in inventory:
  qq=[r for r in audit if r['dataset']==e['dataset'] and r['scene']==e['scene']];assert len(qq)==e['queries'];stats=collections.Counter()
  with np.load(e['path']) as archive:z={k:archive[k] for k in archive.files}
  for i,q in enumerate(qq):
   a,b=z['offsets'][i:i+2];pair=z['pair'][a:b];query=z['query'][i];y=z['labels'][a:b];dp,dq=models[q['seed']](pair[None],query[None]);prior=np.log(np.maximum(pair[:,0],1e-8)/.8).astype(np.float64);no=float(dq[0]);reward=prior+(dp[0]-dq[0]).astype(np.float64);negative=y==0;positive=y==1;reference=float(reward[positive].max()) if positive.any() else 0.
   positive_reward=negative&(reward>0);beats_reference=negative&(reward>=reference);stats['queries']+=1;stats['known_negative_pairs']+=int(negative.sum());stats['negative_pairs_positive_reward']+=int(positive_reward.sum());stats['negative_pairs_beat_correct_reference']+=int(beats_reference.sum());stats['queries_with_positive_reward_negative']+=int(positive_reward.any());stats['queries_with_negative_beating_reference']+=int(beats_reference.any());stats['actual_known_wrong_selected_queries']+=int(q['known_wrong_selected'])
   details.append(dict(dataset=e['dataset'],scene=e['scene'],seed=q['seed'],frame=q['frame'],fingerprint=q['fingerprint'],negative_pairs=int(negative.sum()),negative_positive_reward=int(positive_reward.sum()),negative_beats_correct=int(beats_reference.sum()),max_negative_reward=float(reward[negative].max()) if negative.any() else None,correct_reference_reward=reference,no_match_logit=no))
  d=totals.setdefault(e['dataset'],collections.Counter());d.update(stats)
 c.save(c.OUT/'hardness.json',dict(summary={k:dict(v) for k,v in totals.items()},definition='KnownnegativeEMA/geometryobservedpair. Positive-reward negative couldbeatnomatch; reference-beatingnegativebeatsbestpositiveifpresentelse nomatch. Localrowscorediagnostic,notactualHungarianassignmentorindependentidentityproof. No data filtering/training weighting from this audit.',details=details));print({k:dict(v) for k,v in totals.items()},flush=True)
if __name__=='__main__':main()
