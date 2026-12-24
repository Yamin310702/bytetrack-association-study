import common as c
import json,pickle,collections
def main():
 p=c.verify();parent=c.ROOT/'learned_safe_recovery_v73/results';old=pickle.load((parent/'examples.pkl').open('rb'));extra=pickle.load((c.OUT/'extra_examples.pkl').open('rb'));assert all(r['phase']=='train' for r in extra);assert len({r['sampling_hash'] for r in old+extra})==len(old+extra)
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(old+extra,h,protocol=5)
 c.save(c.OUT/'training_examples_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),extra_sha256=c.sha(c.OUT/'extra_examples.pkl')));c.save(c.OUT/'examples_metadata.json',[{k:v for k,v in r.items() if k!='features'} for r in old+extra]);locks={};alllabels=[]
 for seed in p['seeds']:
  original=json.loads((parent/f'labels_s{seed}.json').read_text());new=json.loads((c.OUT/f'extra_labels_s{seed}.json').read_text());assert all(r['phase']=='train' and r['risk_label']==0 for r in new);combined=original+new;c.save(c.OUT/f'labels_s{seed}.json',combined);locks[str(seed)]=c.sha(c.OUT/f'labels_s{seed}.json');alllabels.extend(combined)
 c.save(c.OUT/'labels_lock.json',locks);stats=[]
 for phase in ['train','selection']:
  rr=[r for r in alllabels if r['phase']==phase];stats.append(dict(phase=phase,total=len(rr),safe_labels=dict(collections.Counter(r['safe_label'] for r in rr)),risk_labels=dict(collections.Counter(r['risk_label'] for r in rr))))
 c.save(c.OUT/'assembled_stats.json',stats);print(json.dumps(stats,indent=2));c.verify()
if __name__=='__main__':main()
