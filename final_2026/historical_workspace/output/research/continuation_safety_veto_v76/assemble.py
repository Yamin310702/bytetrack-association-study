import boot as b
import pickle,json,collections
def main():
 p=b.verify();old=pickle.load((b.c.OUT/'examples.pkl').open('rb'));extra=pickle.load((b.OUT/'extra.pkl').open('rb'));rows=old+extra;assert len({r['case'] for r in rows})==len(rows)
 with (b.OUT/'examples.pkl').open('wb') as h:pickle.dump(rows,h,protocol=5)
 labels=[r for s in p['seeds'] for r in json.loads((b.c.OUT/f'labels_s{s}.json').read_text())]+[r for s in p['seeds'] for r in json.loads((b.OUT/f'extra_labels_s{s}.json').read_text())];assert len(labels)==len(rows);b.save(b.OUT/'labels.json',labels);b.save(b.OUT/'training_lock.json',dict(examples_sha256=b.sha(b.OUT/'examples.pkl'),labels_sha256=b.sha(b.OUT/'labels.json')));b.save(b.OUT/'data_stats.json',{phase:dict(total=sum(r['phase']==phase for r in labels),safe=dict(collections.Counter(r['safe_label'] for r in labels if r['phase']==phase)),risk=dict(collections.Counter(r['risk_label'] for r in labels if r['phase']==phase))) for phase in ['train','selection']});print(json.dumps(json.loads((b.OUT/'data_stats.json').read_text()),indent=2))
if __name__=='__main__':main()
