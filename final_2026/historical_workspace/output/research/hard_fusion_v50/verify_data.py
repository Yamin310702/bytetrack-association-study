import common as c
import json,numpy as np,collections

def main():
 p=c.prepare();audits=json.loads((c.OUT/'hard_audit.json').read_text());receipt=json.loads((c.OUT/'collection.json').read_text());owner=c.module('v50_independent_label_check',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;entries={e['sequence']:e for e in p['inputs'] if e['phase']=='train'};gt={s:np.loadtxt(e['GT'],delimiter=',',ndmin=2) for s,e in entries.items()};z=np.load(c.OUT/'hard_train.npz');blocks=set();fpset=set()
 assert len(audits)==len(z['query'])==receipt['rows'];assert c.sha(c.OUT/'hard_train.npz')==receipt['sha256']
 for i,r in enumerate(audits):
  assert r['scene'] in entries;e=entries[r['scene']];assert 1<=r['local_frame']<=e['info']['validation_frames'];assert r['original_frame']==e['info']['first_original_frame']+r['local_frame']-1;g=gt[r['scene']];g=g[g[:,0]==r['original_frame']];owners=[owner(b,g) for b in r['candidate_boxes']];assert owners==r['candidate_owners'];y=np.array([-1 if o is None else int(o==r['source_GT']) for o in owners]);a,b=z['offsets'][i:i+2];np.testing.assert_array_equal(y,z['labels'][a:b]);assert ((g[:,1]==r['source_GT'])&(g[:,6]!=0)&(g[:,7]==1)).any();assert r['fingerprint'] not in fpset;fpset.add(r['fingerprint']);block=(r['scene'],r['source_GT'],r['stage'],(r['local_frame']-1)//30,r['kind']);assert block not in blocks;blocks.add(block)
 c.save(c.OUT/'data_checks.json',dict(all_124_candidate_labels_recomputed=True,hard_rows=len(audits),all_inside_original_train_windows=True,no_validation_scenes=True,fingerprints_unique=True,temporal_caps_verified=True,not_independent_examples=True));print('DATA VERIFIED',len(audits),receipt['kind_counts'],flush=True)
if __name__=='__main__':main()
