import settings_five as s
from features_five import vector
import numpy as np,json,copy,collections

def owner(box,rows):
    if not len(rows):return None
    b=rows[:,2:6].copy();b[:,2:]+=b[:,:2];a=s.iou_matrix([box],b)[0];valid=(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0);hits=np.flatnonzero((a>=.5)&valid)
    if len(hits)!=1 or ((a>=.5)&~valid).any():return None
    return int(rows[hits[0],1])
def main():
    s.freeze();inventories=[]
    for phase in ['train','validation']:
        for scene,info in s.split(phase).items():
            path=s.OUT/'data'/f'{phase}_{scene}.npz';marker=path.with_suffix('.json')
            if marker.exists():inventories.append(json.loads(marker.read_text()));continue
            z=np.load(s.cache_path(phase,scene));tracker=s.Tracker(info['fps'],0,None);anchors=[];exports=[]
            for f in range(1,info['validation_frames']+1):
                b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]];out=tracker.update(b,np.zeros((len(b),64),np.float32));exports.extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out])
                for t in tracker.tracks:
                    if not t.confirmed or t.last_seen!=f or len(t.history)<5:continue
                    kf=copy.deepcopy(t.filter);centres={}
                    for gap in range(1,9):kf.predict();centres[gap]=kf.x[:2].copy()
                    anchors.append(dict(frame=f,track=t.id,history=copy.deepcopy(t.history[-5:]),KF=centres))
            if phase=='validation':
                ref=np.loadtxt(s.V22/'arms/original/tracking/validation/MOT17/trackers/s20261201_r640_a000/data'/f'{scene}.txt',delimiter=',',ndmin=2);a=np.array(exports,float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
            # GT labels are applied only after the causal source rollout.
            gtpath=s.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};features=[];targets=[];kfoutputs=[];metadata=[];unknown=0;missing=0
            for anchor in anchors:
                hist=anchor['history'];ids=[owner(h[1],gts.get(info['first_original_frame']+h[0]-1,np.empty((0,9)))) for h in hist]
                if ids[0] is None or any(g!=ids[0] for g in ids):unknown+=1;continue
                gid=ids[0]
                for gap in s.GAPS:
                    f=anchor['frame']+gap
                    if f>info['validation_frames']:continue
                    original=info['first_original_frame']+f-1;rows=gts.get(original,np.empty((0,9)));target=rows[(rows[:,1]==gid)&(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0)]
                    if len(target)!=1:missing+=1;continue
                    x,center,wh=vector(hist,f,info['fps']);y=(target[0,2:4]+target[0,4:6]/2-center)/wh;kf=(anchor['KF'][gap]-center)/wh;features.append(x);targets.append(y);kfoutputs.append(kf);metadata.append([anchor['frame'],f,anchor['track'],gid,gap,float(target[0,8])])
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,x=np.array(features,np.float32),y=np.array(targets,np.float32),KF=np.array(kfoutputs,np.float32),meta=np.array(metadata,float));summary=dict(phase=phase,scene=scene,frames=info['validation_frames'],observed_anchors=len(anchors),unknown_or_inconsistent_source_anchors=unknown,missing_future_GT=missing,examples=len(features),people=len({r[3] for r in metadata}),horizons=dict(collections.Counter(str(r[4]) for r in metadata)),GT_sha256=s.digest(gtpath),path=str(path.relative_to(s.OUT)),sha256=s.digest(path));s.save(marker,summary);inventories.append(summary);print('COLLECTED',phase,scene,len(features),flush=True)
    assert sum(r['examples'] for r in inventories if r['phase']=='train')>100;assert sum(r['examples'] for r in inventories if r['phase']=='validation')>50;s.save(s.OUT/'data_inventory.json',inventories);print('FIVE-POSITION DATA COMPLETE',flush=True)
if __name__=='__main__':main()
