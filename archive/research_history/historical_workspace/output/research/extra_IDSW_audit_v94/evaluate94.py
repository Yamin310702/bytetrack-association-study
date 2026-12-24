import common94 as c,json,csv,configparser,argparse

def main(phase):
 p=c.verify();layouts=json.loads((c.OUT/f'{phase}_layout.json').read_text())
 if phase=='train':
  manifest=[]
  for inp in c.a.inputs():
   seq=inp['sequence'];N=p['train_end'][seq];rows=[]
   with open(inp['GT']) as f:
    for r in csv.reader(f):
     if int(float(r[0]))<=N:rows.append(r)
   rows.sort(key=lambda r:(int(float(r[0])),int(float(r[1]))));root=c.OUT/'evaluation_GT/train'/seq;(root/'gt').mkdir(parents=True,exist_ok=True)
   with (root/'gt/gt.txt').open('w',newline='') as f:csv.writer(f).writerows(rows)
   ini=configparser.ConfigParser();ini.read(c.a.Path(inp['images']).parent/'seqinfo.ini');ini['Sequence']['seqLength']=str(N)
   with (root/'seqinfo.ini').open('w') as f:ini.write(f)
   manifest.append(dict(scene=seq,frames=N,GT_sha256=c.sha(root/'gt/gt.txt')))
  gt=c.OUT/'evaluation_GT/train';c.save(c.OUT/'train_GT_manifest.json',manifest)
 else:gt=c.a.a.a.OUT/'evaluation_GT/internal'
 n=c.module('v94_native_'+phase,c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:layouts}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,json.loads((c.OUT/f'{phase}_methods.json').read_text()),cls,metrics);c.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['train','internal'],required=True);main(q.parse_args().phase)
