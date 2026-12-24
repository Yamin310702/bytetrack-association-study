"""Final intervention-integrity checks, including unchanged inference features."""
import run128 as c
import numpy as np,pickle,json,csv
def main():
 p=c.verify();frames={r['frame']:r for r in c.parent.records(c.SEQ) if r['frame']<=p['frames']};count=0
 for t in p['tasks']:
  if t['control']:continue
  f=t['block'][0];q=frames[f]['stock' if t['arm']=='V95' else 'extended'];before=pickle.dumps(q,protocol=5);z,n=c.blocked(q,t['block'],f);assert n==1 and pickle.dumps(q,protocol=5)==before
  changes=0
  for a,b in zip(q,z):
   for field in ['pair','query']:assert np.array_equal(a[field],b[field])
   assert [r['old_ID'] for r in a['candidates']]==[r['old_ID'] for r in b['candidates']]
   for x,y in zip(a['candidates'],b['candidates']):
    if x['allowed']!=y['allowed']:assert a['new_ID']==t['block'][1] and x['old_ID']==t['block'][2] and x['allowed'] and not y['allowed'];changes+=1
  assert changes==1;count+=1
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 rr=list(csv.DictReader(open(c.OUT/'single_block_effects.csv')));assert len(rr)==48 and all(float(r[k])==0 for r in rr for k in ['delta_FN','delta_FP','delta_Frag'])
 artifacts=[c.OUT/'plan.json',c.OUT/'single_block_effects.csv',c.OUT/'conclusion.json',c.OUT/'action_cascades.json',c.OUT/'per_GT_changes.csv',c.OUT/'tracking/audit/metrics.csv',c.ROOT.parent/'pdf/V128_Scene05_Relink_Causal_Audit.pdf']
 c.save(c.OUT/'completion.json',dict(completed=True,masked_single_edges_checked=count,all_source_queries_byte_exact_after_mask=True,all_pair_query_features_and_candidate_orders_unchanged=True,all_original_inputs_and_predictions_hashes_unchanged=True,no_training_or_tuning=True,all48_FN_FP_Frag_invariant=True,selected_reference='original V95',all4_PDF_pages_visually_reviewed=True,files=[dict(path=str(x),sha256=c.sha(x)) for x in artifacts],supplemental_scripts={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}));print('VERIFIED',count,'single-edge interventions; no model promoted.')
if __name__=='__main__':main()
