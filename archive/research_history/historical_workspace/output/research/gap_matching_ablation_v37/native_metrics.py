"""Pure NumPy/SciPy TrackEval driver: no Torch/model imports in metric runtime."""
from pathlib import Path
import sys,re,types,importlib.util,json,csv
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
LAYOUT=json.loads((HERE/'results/layout.json').read_text());ROOT=Path(LAYOUT['ROOT']);OUT=Path(LAYOUT['OUT'])

def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,ensure_ascii=False))
def write(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(path):return __import__('hashlib').sha256(path.read_bytes()).hexdigest()
def loadmodule(name,path,patch=lambda x:x):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    code=re.sub(r'np\.(float|int|bool)\b',r'\1',path.read_text());exec(compile(patch(code),str(path),'exec'),module.__dict__);return module

def modules():
    vendor=ROOT/'custom_opencv_tracker/full_video_study/vendor/trackeval'
    for sub in ['', 'datasets','metrics']:
        name='trackeval'+('.'+sub if sub else '');m=types.ModuleType(name);m.__path__=[str(vendor/sub)];sys.modules[name]=m
    def dataset_patch(code):
        anchor='        # Re-label IDs such that there are no empty IDs'
        assert code.count(anchor)==1
        return code.replace(anchor,"        data['original_gt_ids'] = data['gt_ids'].copy()\n        data['original_tracker_ids'] = data['tracker_ids'].copy()\n"+anchor)
    def clear_patch(code):
        anchor="            res['IDSW'] += np.sum(is_idsw)";assert code.count(anchor)==1
        return code.replace(anchor,anchor+"\n            if getattr(self, 'observe_match', None) is not None:\n                for i,j,sw in zip(match_rows,match_cols,is_idsw):\n                    self.observe_match(t+1,int(data['original_tracker_ids'][t][j]),int(data['original_gt_ids'][t][i]),float(similarity[i,j]),bool(sw))\n")
    def identity_patch(code):
        anchor='        match_rows, match_cols = linear_sum_assignment(fn_mat + fp_mat)';assert code.count(anchor)==1
        return code.replace(anchor,'        safe_cost=np.add(fn_mat,fp_mat,out=np.empty_like(fn_mat))\n        match_rows, match_cols = linear_sum_assignment(safe_cost)')
    ds=loadmodule('trackeval.datasets.mot_challenge_2d_box',vendor/'datasets/mot_challenge_2d_box.py',dataset_patch)
    metrics=[loadmodule('trackeval.metrics.'+n,vendor/'metrics'/f'{n}.py',p) for n,p in [('clear',clear_patch),('hota',lambda x:x),('identity',identity_patch)]]
    return ds.MotChallenge2DBox,[metrics[0].CLEAR({'PRINT_CONFIG':False}),metrics[1].HOTA(),metrics[2].Identity({'PRINT_CONFIG':False})]

def dataset(cls,trackerroot,split,methods):
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'detector_pipeline_swap/results/common_gt'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,
        BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()})
    return cls(cfg)

def evaluate_tracking(phase,methods,cls,metrics):
    root=OUT/'tracking'/phase;split=LAYOUT['splits'][phase];ds=dataset(cls,root/'MOT17/trackers',split,methods);rows=[];matches=[];frame_rows=[];oracles=[]
    for method in methods:
        results={m.get_name():{} for m in metrics}
        for scene in split:
            path=root/'MOT17/trackers'/method/'data'/f'{scene}.txt';assert digest(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');hits={}
            def observe(f,t,g,ov,sw):hits.setdefault(f,[]).append((t,g,ov,sw))
            metrics[0].observe_match=observe
            for metric in metrics:results[metric.get_name()][scene]=metric.eval_sequence(data)
            counts=np.zeros((data['num_gt_ids'],data['num_tracker_ids']),np.int64)
            for gt,tr,sim in zip(data['gt_ids'],data['tracker_ids'],data['similarity_scores']):
                a,b=np.nonzero(sim>=.5);np.add.at(counts,(gt[a],tr[b]),1)
            a,b=linear_sum_assignment(np.negative(counts,out=np.empty_like(counts)));tp=int(counts[a,b].sum());ident=results['Identity'][scene]
            assert tp==ident['IDTP'] and ident['IDFN']==data['num_gt_dets']-tp and ident['IDFP']==data['num_tracker_dets']-tp
            oracles.append(dict(method=method,scene=scene,IDTP=tp,independent_exact=True))
            for f in range(1,split[scene]['validation_frames']+1):
                h=hits.get(f,[]);frame_rows.append(dict(sequence=scene,variant=method,frame=f,TP=len(h),FP=len(data['tracker_ids'][f-1])-len(h),FN=len(data['gt_ids'][f-1])-len(h),IDSW=sum(v[3] for v in h)))
                matches.extend(dict(sequence=scene,variant=method,frame=f,track_id=t,gt_id=g,IoU=ov,IDSW=sw) for t,g,ov,sw in h)
            clear=results['CLEAR'][scene]
            subset=frame_rows[-split[scene]['validation_frames']:]
            for key,native in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert sum(q[key] for q in subset)==int(clear[native])
        for metric in metrics:results[metric.get_name()]['COMBINED_SEQ']=metric.combine_sequences(results[metric.get_name()])
        for scene in list(split)+['COMBINED_SEQ']:
            clear,hota,ident=[results[k][scene] for k in ['CLEAR','HOTA','Identity']]
            rows.append(dict(sequence=scene,variant=method,IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),DetA=100*float(np.mean(hota['DetA'])),AssA=100*float(np.mean(hota['AssA'])),TP=int(clear['CLR_TP']),
                IDSW=int(clear['IDSW']),FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),Frag=int(clear['Frag']),IDTP=int(ident['IDTP']),IDFP=int(ident['IDFP']),IDFN=int(ident['IDFN'])))
        print(phase,method,'HOTA',round(rows[-1]['HOTA'],3),'IDF1',round(rows[-1]['IDF1'],3),flush=True)
    write(root/'metrics.csv',rows);write(root/'combined_metrics.csv',[r for r in rows if r['sequence']=='COMBINED_SEQ']);write(root/'frame_audit.csv',frame_rows);write(root/'CLEAR_matches.csv',matches);write(root/'independent_identity.csv',oracles)
    return [r for r in rows if r['sequence']=='COMBINED_SEQ'],matches
