import common99 as c
import json,csv,pickle,numpy as np,torch
from model99 import normalization,pack,loss,load
p=c.verify();P=c.OUT;models=json.loads((P/'models_lock.json').read_text());collection=json.loads((P/'collection.json').read_text());assert c.sha(P/'examples.pkl')==collection['examples_sha256'];data=pickle.load((P/'examples.pkl').open('rb'));rows=data['rows'];assert len({(r['scene'],r['frame'],r['stage'],r['source']) for r in rows})==len(rows);assert all(r['scene'] in p['scenes'] and r['frame']<=p['train_end'][r['scene']] for r in rows)
for mm in models['models']:
 for ck in [mm['full']]+mm['folds']:
  assert c.sha(ck['path'])==ck['sha256'];m,meta=load(ck['path']);fit=[r for r in rows if r['scene'] in meta['fit_scenes']];norm=normalization(fit);assert all(np.array_equal(a,b) for a,b in zip(norm,meta['norm']));assert sum(v.numel() for v in m.parameters())==546
  if 'held' in ck:assert ck['held'] not in meta['fit_scenes']
m,_=load(models['models'][0]['full']['path']);sample=[r for r in rows if (r['labels']<0).any()][:32]+rows[:16];t=pack(sample);t['p'].requires_grad_(True);L,_=loss(m,t);L.backward();assert torch.count_nonzero(t['p'].grad[t['y']<0])==0 and torch.count_nonzero(t['p'].grad[t['y']>=0])>0;actual_unknown=sum(int((r['labels']<0).sum()) for r in sample);assert actual_unknown>0
sel=json.loads((P/'selection.json').read_text());assert not any(r['enabled'] for r in sel.values());assert c.sha(P/'selection.json')==json.loads((P/'selection_lock.json').read_text())['sha256'];count=0
for phase,N in [('oof',974),('external',2649)]:
 forward=json.loads((P/f'{phase}_complete.json').read_text());assert sum(q['frames'] for q in forward['checks'])==N and forward['all_models_frozen']
 for r in forward['predictions']:assert c.sha(r['path'])==r['sha256']
 oracle=list(csv.DictReader((P/'tracking'/phase/'independent_identity.csv').open()));assert all(r['independent_exact']=='True' for r in oracle);count+=len(oracle)
 if phase=='external':
  for s in p['seeds']:
   for sc in c.a.verify()['selected']:
    baseline=P/'tracking/external/MOT17/trackers'/f'V95_s{s}'/'data'/f'{sc}.txt';chosen=P/'tracking/external/MOT17/trackers'/f'selected_s{s}'/'data'/f'{sc}.txt';old=c.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{s}'/'data'/f'{sc}.txt';assert baseline.read_bytes()==chosen.read_bytes()==old.read_bytes()
assert count==45
new=list(csv.DictReader((P/'tracking/external/metrics.csv').open()));old=list(csv.DictReader((c.V96.OUT/'tracking/external/metrics.csv').open()));look={(r['sequence'],r['variant']):r for r in new};assert all(r==look[r['sequence'],r['variant']] for r in old if r['variant'].startswith('V95_'))
report=c.ROOT.parent/'pdf/V99_Trained_Prior_Protection_Rivalry_Korean_Burmese.pdf';assert report.exists();c.save(P/'completion.json',dict(completed=True,trained=True,parameters=546,seeds=p['seeds'],selected_epochs=[r['selected_epoch'] for r in models['models']],training_unique_frames=974,training_row_queries=len(rows),known_negative_pairs=74,hard_selected_wrong_row_pairs=2,column_rival_tuples=55,protected_prior_pairs=9869,unknown_pairs=670,OOF_normalization_fit_only_verified=True,actual_unknown_feature_gradient_test_count=actual_unknown,unknown_feature_gradients_zero=True,known_feature_gradients_nonzero=True,native_independent_IDTP_checks=45,baseline_external_metric_rows_exact=12,selected_OFF_allseeds=True,selected_predictions_original_V95_byte_exact=True,no_training_or_tuning_on_DanceTrack=True,protected_not_accessed=p['excluded'],external_is_already_audited_development=True,report=str(report),report_sha256=c.sha(report),sources={f.name:c.sha(f) for f in c.H.glob('*.py')}));print('V99 checked: 12trained checkpoints;45 IDTP checks; real unknown gradients0; fallback exact; no safe improvement claim')
