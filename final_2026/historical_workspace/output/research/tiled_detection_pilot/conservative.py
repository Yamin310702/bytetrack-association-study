"""Exploratory amendment: preserve full-frame boxes; add confident nonduplicates."""
import json
import importlib.util
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tile_amendment_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
OUT=HERE/'conservative_results'
NEW_SCORE=.60
DUPLICATE_IOS=.80

def ios(a,b):
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    wh=np.maximum(hi-lo,0);intersection=wh[:,:,0]*wh[:,:,1]
    aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]);bb=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    denominator=np.minimum(aa[:,None],bb[None,:])
    return np.divide(intersection,denominator,out=np.zeros_like(intersection),where=denominator>0)

def augment(full,fused):
    chosen=[]
    for row in sorted(fused,key=lambda x:-x[4]):
        if row[4]<NEW_SCORE:continue
        existing=np.vstack([full,np.asarray(chosen).reshape(-1,5)])
        if len(existing) and (ios(row[None,:4],existing[:,:4])>=DUPLICATE_IOS).any():continue
        chosen.append(row.copy())
    return np.vstack([full,np.asarray(chosen,dtype=float).reshape(-1,5)])

def main():
    OUT.mkdir(exist_ok=True)
    baseplan=json.loads((c.OUT/'plan.json').read_text())
    plan=dict(amendment='Exploratory extension after naive tiled pilot showed increased FP; not an independent/preplanned validation.',
        new_candidate_score=NEW_SCORE,duplicate_ios=DUPLICATE_IOS,
        policy='Preserve every original full-frame box and its score. Consider only score >=.60 rows from existing fused full+tiles pool; discard if intersection/minimum-area >=.80 with any preserved or accepted box. No tracker changes.',
        no_grid_search='Single fixed conservative rule; evaluated on the same 33 sampled frames. All samples and GT preprocessing unchanged.',
        base_plan_sha256=c.m.study.sha256(c.OUT/'plan.json'),source_sha256=c.m.study.sha256(Path(__file__)))
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:c.m.study.save_json(path,plan)
    # Contained partial duplicates must be removed even at low IoU.
    full=np.array([[0.,0.,40.,100.,.2]])
    pool=np.array([[0.,0.,40.,40.,.9],[100.,0.,140.,100.,.8]])
    out=augment(full,pool);assert len(out)==2 and np.array_equal(out[0],full[0])
    rows=[];preserved={}
    for benchmark,root,infos in c.m.datasets():
        cls,_=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(c.ROOT/'threshold_sweep/results'/benchmark/'trackers'),
            TRACKERS_TO_EVAL=['fixed010'],BENCHMARK=benchmark,SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,
            PRINT_CONFIG=False,SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name'];frames=baseplan['samples'][scene];outputs=[];saved={}
            with np.load(c.OUT/'detections'/(scene+'.npz')) as d:
                for frame in frames:
                    full=d[f'frame_{frame}_full'];fused=d[f'frame_{frame}_tiled']
                    out=augment(full,fused)
                    assert np.array_equal(out[:len(full)],full)
                    preserved[f'{scene}/{frame}']=True;outputs.append(out);saved[f'frame_{frame}_augmented']=out
            dest=OUT/'detections';dest.mkdir(exist_ok=True);np.savez_compressed(dest/(scene+'.npz'),**saved)
            gt=np.loadtxt(root/'gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
            data=dataset.get_preprocessed_seq_data(c.offline_data(scene,frames,gt,outputs),'pedestrian')
            rows.extend(c.count_matches(data,frames,'conservative_augmentation',benchmark,scene))
    c.c.write(OUT/'frame_metrics.csv',rows)
    combined=[]
    for benchmark in ('MOT17','MOT20'):
        selected=[r for r in rows if r['benchmark']==benchmark]
        totals={k:sum(r[k] for r in selected) for k in ('GT','detections_after_preproc','TP','FP','FN','GT_with_any_iou05_support')}
        combined.append(dict(benchmark=benchmark,method='conservative_augmentation',frames=len(selected),**totals,
            detection_recall_pct=100*totals['TP']/totals['GT'],detection_precision_pct=100*totals['TP']/totals['detections_after_preproc']))
    c.c.write(OUT/'combined_metrics.csv',combined)
    c.m.study.save_json(OUT/'checks.json',dict(all_33_original_detection_arrays_preserved=preserved,contained_duplicate_control=True,
        detector_only=True,GT_never_used_for_filter=True,exploratory_same_pilot_data=True))
    for r in combined:print(r)

if __name__=='__main__':main()
