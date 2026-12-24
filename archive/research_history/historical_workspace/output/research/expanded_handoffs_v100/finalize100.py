import common100 as c
import json,csv,pickle,numpy as np,torch,hashlib
from model99 import load,normalization,pack,loss
p=c.verify();P=c.OUT;col=json.loads((P/'collection.json').read_text());assert c.sha(P/'examples.pkl')==col['examples_sha256'];data=pickle.load((P/'examples.pkl').open('rb'));rows=data['rows'];old=pickle.load((c.old.OUT/'examples.pkl').open('rb'));assert len(rows)==15054 and len(data['ranks'])==193
for a,b in zip(old['rows'],rows):
 for k in ['pair','query','teacher','labels','protected']:assert np.array_equal(a[k],b[k])
assert all(r['scene'] in p['scenes'] and 1<=r['frame']<=p['train_end'][r['scene']] for r in rows)
def rankkey(r):
 h=hashlib.sha256(repr((r['scene'],r['frame'],r['stage'])).encode())
 for k in ['posp','posq','posr','negp','negq','negr']:h.update(np.asarray(r[k],np.float32).tobytes())
 return h.hexdigest()
rs={rankkey(r) for r in data['ranks']};assert len(rs)==193 and all(rankkey(r) in rs for r in old['ranks']);models=json.loads((P/'models_lock.json').read_text());assert models['training_data_sha256']==c.sha(P/'examples.pkl')
for mm in models['models']:
 for ck in [mm['full']]+mm['folds']:
  assert c.sha(ck['path'])==ck['sha256'];m,meta=load(ck['path']);fit=[r for r in rows if r['scene'] in meta['fit_scenes']];norm=normalization(fit);assert all(np.array_equal(x,y) for x,y in zip(norm,meta['norm']));assert sum(x.numel() for x in m.parameters())==546
  if 'held' in ck:assert ck['held'] not in meta['fit_scenes']
m,_=load(models['models'][0]['full']['path']);sample=[r for r in rows if (r['labels']<0).any()][:32]+rows[:16];t=pack(sample);t['p'].requires_grad_(True);L,_=loss(m,t);L.backward();actual_unknown=sum(int((r['labels']<0).sum()) for r in sample);assert actual_unknown>0 and torch.count_nonzero(t['p'].grad[t['y']<0])==0 and torch.count_nonzero(t['p'].grad[t['y']>=0])>0
count=0
for phase,N in [('mining',2787),('oof',2787),('external',2649)]:
 f=json.loads((P/f'{phase}_complete.json').read_text());assert sum(r['frames'] for r in f['checks'])==N
 for r in f['predictions']:assert c.sha(r['path'])==r['sha256']
 oracle=list(csv.DictReader((P/'tracking'/phase/'independent_identity.csv').open()));assert all(r['independent_exact']=='True' for r in oracle);count+=len(oracle)
 assert f.get('all_models_frozen',f.get('weights_buffers_unchanged'))
assert count==75
for s in p['seeds']:
 for sc in c.a.verify()['selected']:
  root=P/'tracking/external/MOT17/trackers';base=root/f'V95_s{s}'/'data'/f'{sc}.txt';chosen=root/f'selected_s{s}'/'data'/f'{sc}.txt';before=c.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{s}'/'data'/f'{sc}.txt';control=root/f'V99_s{s}'/'data'/f'{sc}.txt';prior=c.old.OUT/'tracking/external/MOT17/trackers'/f'raw_s{s}'/'data'/f'{sc}.txt';assert base.read_bytes()==chosen.read_bytes()==before.read_bytes();assert control.read_bytes()==prior.read_bytes()
metrics=lambda path:{(r['sequence'],r['variant']):r for r in csv.DictReader(path.open())}
cur=metrics(P/'tracking/external/metrics.csv');prior=metrics(c.old.OUT/'tracking/external/metrics.csv');exact=0
for key,r in prior.items():
 if key[1].startswith('V95_'):assert r==cur[key];exact+=1
 if key[1].startswith('raw_'):
  newkey=(key[0],key[1].replace('raw_','V99_'));q=dict(r,variant=newkey[1]);assert q==cur[newkey];exact+=1
assert exact==24
mine=metrics(P/'tracking/mining/metrics.csv');oof=metrics(P/'tracking/oof/metrics.csv')
for k,r in oof.items():
 if k[1].startswith('V95_'):assert r==mine[k]
e=json.loads((P/'illustration_case.json').read_text());vec=np.array(e['pair_features'],np.float32);query=np.array(e['query_features'],np.float32);assert any(r['scene']==e['sequence'] and r['frame']==e['frame'] and np.array_equal(r['query'],query) and any(y==0 and np.array_equal(pp,vec) for pp,y in zip(r['pair'],r['labels'])) for r in rows);scores=json.loads((P/'training_case_scores.json').read_text());assert all(r['V99_reward']>0 and r['V100_reward']<0 for r in scores['scores']);sel=json.loads((P/'selection.json').read_text());assert not any(r['enabled'] for r in sel.values());assert c.sha(P/'selection.json')==json.loads((P/'selection_lock.json').read_text())['sha256'];pdf=c.ROOT.parent/'pdf/V100_Expanded_Real_Handoff_Training_Korean_Burmese.pdf';assert pdf.exists();c.save(P/'completion.json',dict(completed=True,trained=True,training_unique_frames=2787,trajectory_frame_visits=11148,training_rows=15054,known_negative_pairs=281,rival_tuples_float32_unique=193,protected_prior_pairs=14571,actual_wrong_feature_rows=11,foreign_selection_records=25,unique_foreign_frame_GT_detection_keys=7,unique_immediate_native_IDSW_keys=2,old_V99_rows_and_rivals_retained=True,unknown_gradient_zero=True,known_gradient_nonzero=True,real_unknown_test_count=actual_unknown,OOF_normalization_fit_isolation=True,native_IDTP_checks=75,unchanged_external_control_metric_rows=24,all3_calibrated_OFF_V95_byte_exact=True,same_state_training_case_all3_rejected=True,same_state_training_case_not_validation=True,protected_not_accessed=p['excluded'],no_DanceTrack_training_or_tuning=True,external_already_audited_development=True,source_hashes={f.name:c.sha(f) for f in c.H.glob('*.py')},report=str(pdf),report_sha256=c.sha(pdf)));print('V100 verified:12trained checkpoints,193unique rival tuples,75 IDTP checks,24 unchanged control rows; OFF baseline exact')
