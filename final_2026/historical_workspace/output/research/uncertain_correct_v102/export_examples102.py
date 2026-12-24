"""Readable training-only labels, no external GT."""
import common102 as c
import pickle,numpy as np,collections
p=c.verify();data=pickle.load((c.OUT/'examples.pkl').open('rb'))['rows'];out=[];names=['clear_correct_person','uncertain_correct_person','known_wrong_person']
for r in data:
 for j,k in enumerate(r['det_indices']):
  y=int(r['labels'][j]);out.append(dict(scene=r['scene'],frame=r['frame'],stage=r['stage'],source_ID=r['source'],source_GT=r['source_GT'],candidate_detection=k,label=names[y] if y>=0 else 'unknown_excluded',baseline_reward=float(r['teacher'][j]),baseline_selected=r['base_selected']==k,eligible_unused_pair=bool(r['free'][j]),previous_observation_frames='|'.join(str(z[0]) for z in r['source_refs'])))
c.write(c.OUT/'training_labels.csv',out);print('Exported',len(out),'pair rows; unknowns remain explicitly excluded')
