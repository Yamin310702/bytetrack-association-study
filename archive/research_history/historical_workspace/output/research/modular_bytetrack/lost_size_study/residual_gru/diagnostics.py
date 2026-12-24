"""Illustrative event comparisons; no tuning or seed selection."""
import json
from collections import defaultdict
import cv2
import numpy as np
import common as a


def main():
    split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());methods=['F1_reference','Residual_s20261201_gain1']
    cases=[('MOT17-09-FRCNN',11,[203,204,205],'event_avoided'),('MOT17-05-FRCNN',38,[25,26,27],'event_introduced')]
    cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),TRACKERS_FOLDER=str(a.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,
        BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:split[s]['validation_frames'] for s,g,f,n in cases})
    ds=cls(cfg);audit=[];summaries=[]
    for scene,gid,frames,name in cases:
        gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        gtrows={int(r[0]):r for r in gt if int(r[1])==gid};hits={}
        for method in methods:
            matched={}
            def observe(f,t,g,v,sw):
                if int(g)==gid:matched[int(f)]=(int(t),float(v),bool(sw))
            metrics[0].observe_match=observe;d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');metrics[0].eval_sequence(d)
            hits[method]=matched
        before=max(f for f in hits[methods[0]] if f<frames[1] and f in hits[methods[1]])
        frames=[before,frames[1],frames[2]]
        raw={m:np.loadtxt(a.OUT/'MOT17/trackers'/m/'data'/(scene+'.txt'),delimiter=',',ndmin=2) for m in methods}
        boxes=np.array([gtrows[f][2:6] for f in frames]);boxes[:,2:]+=boxes[:,:2]
        lo=np.maximum(boxes[:,:2].min(0)-[130,70],0).astype(int);hi=(boxes[:,2:].max(0)+[130,70]).astype(int)
        panels=[]
        for method in methods:
            row=[]
            for frame in frames:
                original=split[scene]['first_original_frame']+frame-1
                from pathlib import Path
                image=cv2.imread(str(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg'))
                assert image is not None
                g=gtrows[frame];b=np.r_[g[2:4],g[2:4]+g[4:6]].astype(int);cv2.rectangle(image,tuple(b[:2]),tuple(b[2:]),(50,220,80),2)
                match=hits[method].get(frame);tid=match[0] if match else None
                if tid is not None:
                    q=raw[method][(raw[method][:,0]==frame)&(raw[method][:,1]==tid)][0];t=np.r_[q[2:4],q[2:4]+q[4:6]].astype(int)
                    cv2.rectangle(image,tuple(t[:2]),tuple(t[2:]),(255,130,30),2)
                crop=image[lo[1]:min(hi[1],image.shape[0]),lo[0]:min(hi[0],image.shape[1])];crop=cv2.resize(crop,(400,360))
                panel=np.full((440,400,3),248,np.uint8);panel[80:]=crop
                title='F1 baseline' if method=='F1_reference' else 'Residual GRU / seed 2 / gain 1'
                cv2.putText(panel,title,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.52,(40,50,60),1,cv2.LINE_AA)
                text=f'Original {original} | G{gid} -> T{tid}' if tid is not None else f'Original {original} | G{gid}: FN'
                cv2.putText(panel,text,(12,45),cv2.FONT_HERSHEY_SIMPLEX,.50,(40,50,60),1,cv2.LINE_AA)
                if match and match[2]:cv2.putText(panel,'ID SWITCH',(12,68),cv2.FONT_HERSHEY_SIMPLEX,.50,(40,40,210),2,cv2.LINE_AA)
                row.append(panel);audit.append(dict(case=name,sequence=scene,variant=method,gt_id=gid,frame=frame,original_frame=original,
                    track_id=tid,IDSW=match[2] if match else None,box_GT_IoU=match[1] if match else None))
            panels.append(np.hstack(row))
        cv2.imwrite(str(a.OUT/(name+'.jpg')),np.vstack(panels));summaries.append(dict(case=name,sequence=scene,gt_id=gid,frames=frames))
    a.write(a.OUT/'illustrative_case_matches.csv',audit);a.save(a.OUT/'illustrative_cases.json',summaries)
    for q in audit:print(q)


if __name__=='__main__':main()
