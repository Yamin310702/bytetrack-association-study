"""Readable training-only examples; no new labels or model changes."""
import common105 as c
import pickle,json,collections
p=c.verify();d=pickle.load((c.OUT/'examples.pkl').open('rb'));out=[]
for r in d['rows']:
 for j,old in enumerate(r['candidate_IDs']):out.append(dict(scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],confirmation=r['confirmation'],age=r['age'],old_ID=old,target_GT=r['target_GT'],correct_prior_ID_before_birth=r['prior_ID'],allowed=bool(r['allowed'][j]),label=int(r['labels'][j]),reason=r['reasons'][j],hard_negative=bool(r['hard_negative'][j]),best_rival_cos=float(r['pair'][j,30]),rival_margin=float(r['pair'][j,31]),new_refs=str(r['new_refs']),source_refs=str(r['source_refs'][j])))
c.write(c.OUT/'training_pairs.csv',out);ranks=[{k:v for k,v in r.items() if k not in ['posp','posq','negp','negq']} for r in d['ranks']];c.write(c.OUT/'training_rivalry_groups.csv',ranks);unique={(r['scene'],r['old_ID'],r['pos_new'],r['neg_new']) for r in ranks};c.save(c.OUT/'collection_summary.json',dict(unique_training_frames=2787,unique_pending_events=len({r['case'] for r in d['rows']}),pending_snapshots=len(d['rows']),positive_snapshots=sum(r['positive'] for r in d['rows']),unique_positive_events=len({r['case'] for r in d['rows'] if r['positive']}),positive_people=len({(r['scene'],r['target_GT']) for r in d['rows'] if r['positive']}),ranking_tuples=len(ranks),unique_rival_groups=len(unique),note='Repeated snapshots/ranking tuples are not independent people or sequences. No synthetic rivalry.'))
print(json.loads((c.OUT/'collection_summary.json').read_text()))
