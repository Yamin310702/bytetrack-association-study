"""Additional people/observed conditions from TRAIN scenes only;holdout unchanged."""
import config_early as c
import sys,json,collections
sys.path.insert(0,str(c.previous.V5))
from collect import unique_owner
import torch,numpy as np

def main():
    c.freeze();torch.set_num_threads(1)
    if (c.OUT/'data_inventory.json').exists():
        print('Completed data inventory retained; verify.py checks its hashes.');return
    old=json.loads((c.V10/'results/data_inventory.json').read_text());labels=list(__import__('csv').DictReader((c.V10/'results/pair_labels.csv').open()))
    source_ids=collections.defaultdict(set)
    for r in labels:source_ids[(r['scene'],int(r['source_frame']),int(r['current_frame']))].add(int(r['source_GT']))
    records=[]
    for r in old['records']:
        records.append(dict(r,path=str(c.V10/'results'/r['path']),origin='original',source_ids=sorted(source_ids[(r['scene'],r['source_frame'],r['current_frame'])])))
    existing={(r['scene'],r['source_frame'],r['current_frame']) for r in records if r['partition']=='train'}
    oldpeople={(r['scene'],g) for r in records if r['partition']=='train' for g in r['source_ids']}
    candidates=[];scenedata={};rawinfo=[]
    for scene in c.previous.prior.prior.base.TRAIN:
        path=c.previous.V5/'results/source_caches'/f'{scene}.npz';cache=np.load(path);boxes=cache['boxes'];vectors=cache['vectors'];offset=cache['offsets']
        gtpath=c.previous.prior.prior.base.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2)
        byframe={};byid=collections.defaultdict(list);vis={}
        for row in gt:
            if row[6]!=0 and row[7]==1:vis[(int(row[0]),int(row[1]))]=float(row[8])
        for f in range(1,len(offset)):
            owned={}
            for i in range(int(offset[f-1]),int(offset[f])):
                if boxes[i,4]<.1:continue
                owner=unique_owner(boxes[i,:4],f,gt)
                if owner is None:continue
                if owner not in owned or boxes[i,4]>boxes[owned[owner],4]:owned[owner]=i
            byframe[f]=owned
            for g,i in owned.items():byid[g].append((f,i))
        scenedata[scene]=(boxes,gt,gtpath)
        rawinfo.append(dict(scene=scene,cache_sha256=c.digest(path),gt_sha256=c.digest(gtpath),identities=len(byid)))
        for g,obs in sorted(byid.items()):
            # Endpoints distributed across the real trajectory, max6anchors/person.
            anchors=sorted(set(np.linspace(0,len(obs)-1,min(6,len(obs))).round().astype(int)))
            for ai in anchors:
                f,i=obs[ai];wh=boxes[i,2:4]-boxes[i,:2]
                for gap in [1,2,4,8,16,32]:
                    current=f+gap;key=(scene,f,current)
                    if key in existing:continue
                    gallery=byframe.get(current,{})
                    if g not in gallery:continue
                    pos=gallery[g];others=[j for k,j in gallery.items() if k!=g]
                    if not others:continue
                    pc=(boxes[pos,:2]+boxes[pos,2:4])/2;pw=boxes[pos,2:4]-boxes[pos,:2]
                    oc=(boxes[others,:2]+boxes[others,2:4])/2
                    distance=np.linalg.norm((oc-pc)/pw,axis=1)
                    near=[j for j,d in zip(others,distance) if d<=3]
                    if not near:continue
                    hard=near[int(np.argmax(vectors[near]@vectors[i]))]
                    remain=[j for j in near if j!=hard]
                    chosen=[hard]
                    if remain:
                        chosen.append(min(remain,key=lambda j:float(np.linalg.norm(((boxes[j,:2]+boxes[j,2:4])/2-pc)/pw))))
                    v0=vis.get((f,g),1.);v1=vis.get((current,g),1.)
                    observed=[vis.get((k,g)) for k in range(f,current+1)]
                    dip=(gap>1 and v0>=.5 and v1>=.5 and all(v is not None for v in observed) and min(observed)<.3)
                    low=min(v0,v1)<.5
                    candidates.append(dict(scene=scene,source_frame=f,current_frame=current,source_id=g,source_index=i,pos_index=pos,neg_indices=chosen,
                        novel=(scene,g) not in oldpeople,low_visibility=low,visibility_dip=dip,gap=gap,appearance_hardness=float(vectors[hard]@vectors[i]),
                        nearby_negative_count=len(near),source_visibility=v0,current_visibility=v1))
        print(scene,'new-pair mining done',flush=True)
    # Cover new people first; at most2distinct image pairs per source person.
    candidates.sort(key=lambda r:(not r['novel'],not r['visibility_dip'],not r['low_visibility'],-r['gap'],-r['appearance_hardness'],r['scene'],r['source_id'],r['source_frame']))
    selected=[];used=set(existing);counts=collections.Counter()
    for cap in [1,2]:
        for r in candidates:
            person=(r['scene'],r['source_id']);key=(r['scene'],r['source_frame'],r['current_frame'])
            if counts[person]>=cap or key in used:continue
            selected.append(r);used.add(key);counts[person]+=1
            if len(selected)==198:break
        if len(selected)==198:break
    for r in selected:
        scene=r['scene'];boxes,gt,gtpath=scenedata[scene];images=[];trs=[];detlabels=[];batchidx=[]
        for idx,f in enumerate([r['source_frame'],r['current_frame']]):
            tensor,tr=c.previous.prior.prior.base.prior.source.image_runtime.letterbox(c.previous.prior.prior.base.DATA/scene/'img1'/f'{f:06d}.jpg');images.append(tensor[0]);trs.append(tr)
            rows=gt[(gt[:,0]==f)&(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0)]
            b=np.c_[rows[:,2],rows[:,3],rows[:,2]+rows[:,4],rows[:,3]+rows[:,5]]
            b[:,[0,2]]=(b[:,[0,2]]*tr['sx']+tr['left'])/320;b[:,[1,3]]=(b[:,[1,3]]*tr['sy']+tr['top'])/320
            b=np.clip(b,0,1);b=b[(b[:,2:]>b[:,:2]).all(1)];detlabels.append(np.c_[(b[:,:2]+b[:,2:])/2,b[:,2:]-b[:,:2]]);batchidx.extend([idx]*len(b))
        indices=[r['pos_index']]+r['neg_indices'];source=np.repeat(boxes[r['source_index'],:4][None],len(indices),0).copy();target=boxes[indices,:4].copy()
        for b,tr in [(source,trs[0]),(target,trs[1])]:
            b[:,[0,2]]=(b[:,[0,2]]*tr['sx']+tr['left'])/320;b[:,[1,3]]=(b[:,[1,3]]*tr['sy']+tr['top'])/320
        path=c.OUT/'additional_pairs'/f"{scene}_{r['source_frame']:06d}_{r['current_frame']:06d}.npz";path.parent.mkdir(parents=True,exist_ok=True)
        y=np.array([1]+[0]*len(r['neg_indices']),np.float32)
        np.savez_compressed(path,img=(torch.stack(images).numpy()*255).round().astype(np.uint8),batch_idx=np.array(batchidx,np.float32),cls=np.zeros((len(batchidx),1),np.float32),
            bboxes=np.concatenate(detlabels).astype(np.float32),source_boxes=source.astype(np.float32),candidate_boxes=target.astype(np.float32),labels=y)
        records.append(dict(partition='train',scene=scene,source_frame=r['source_frame'],current_frame=r['current_frame'],pairs=len(y),positive=1,path=str(path.resolve()),sha256=c.digest(path),
            gt_sha256=c.digest(gtpath),origin='additional_observed_pairs',source_ids=[r['source_id']],low_visibility=r['low_visibility'],visibility_dip=r['visibility_dip'],gap=r['gap']))
    small=[r for r in records if r['partition']=='train' and r['origin']=='original'];large=[r for r in records if r['partition']=='train'];valid=[r for r in records if r['partition']=='validation']
    assert len(small)==99 and len(valid)==26
    totals={}
    for name,a in [('small',small),('expanded',large),('validation',valid)]:
        totals[name]=dict(image_pairs=len(a),pairs=sum(r['pairs'] for r in a),positive=sum(r['positive'] for r in a),source_identities=len({(r['scene'],g) for r in a for g in r['source_ids']}))
    c.save(c.OUT/'data_inventory.json',dict(records=records,totals=totals,additional_pairs=len(selected),all_originals_retained=True,validation_exactly_unchanged=True,
        additional_low_visibility=sum(r['low_visibility'] for r in selected),additional_visibility_dips=sum(r['visibility_dip'] for r in selected),
        additional_gaps=sorted(set(r['gap'] for r in selected)),source_caches=rawinfo,mining_used_training_scenes_only=True))
    c.save(c.OUT/'mining_examples.json',selected)
    print(totals,flush=True)
if __name__=='__main__':main()
