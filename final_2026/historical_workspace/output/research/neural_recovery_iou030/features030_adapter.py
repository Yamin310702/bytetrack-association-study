def features030(tracks,dets,predictions,frame,fps):
    """Features of every IoU>=.30 eligible lost pair; only current/past observations."""
    if not tracks or not dets:return [],np.empty((0,15)),np.empty((0,HISTORY,6)),np.empty(0,dtype=np.int64),np.zeros((len(tracks),len(dets)))
    b=np.stack([d.xyxy for d in dets]);p=np.stack([predictions[t.id] for t in tracks]);ov=c.m.original.iou_matrix(p,b)
    allowed=(ov>=.30)&(np.array([d.score for d in dets])[None]>=.10)
    pairs=list(zip(*np.nonzero(allowed)));masked=np.where(allowed,ov,0.)
    rows=np.sort(masked,axis=1);cols=np.sort(masked,axis=0)
    row_margin=np.subtract(rows[:,-1],rows[:,-2] if rows.shape[1]>1 else 0.)
    col_margin=np.subtract(cols[-1],cols[-2] if cols.shape[0]>1 else 0.)
    base=[];history=[];lengths=[]
    for i,j in pairs:
        t,d=tracks[i],dets[j];pb=predictions[t.id];h=max(float(pb[3]-pb[1]),1.);w=max(float(pb[2]-pb[0]),1.)
        dc=(d.xyxy[:2]+d.xyxy[2:])*.5;pc=(pb[:2]+pb[2:])*.5
        dw=max(float(d.xyxy[2]-d.xyxy[0]),1.);dh=max(float(d.xyxy[3]-d.xyxy[1]),1.)
        _,ma,s=r.motion_distance(t,d.xyxy[None]);state=t.filter.statePre[:,0]
        base.append([ov[i,j],(dc[0]-pc[0])/h,(dc[1]-pc[1])/h,np.log(dw/w),np.log(dh/h),d.score,(frame-t.last_seen-1)/fps,(frame-t.last_high)/fps,np.log1p(max(0.,float(ma[0]))),np.sqrt(s[0,0])/h,np.sqrt(s[1,1])/h,state[4]/h,state[5]/h,row_margin[i],col_margin[j]])
        past=t.observed_history[-HISTORY:];arr=np.zeros((HISTORY,6),dtype=np.float32)
        for k,(f,box,score) in enumerate(past):
            center=(box[:2]+box[2:])*.5;ww=max(float(box[2]-box[0]),1.);hh=max(float(box[3]-box[1]),1.)
            arr[k]=[(center[0]-dc[0])/h,(center[1]-dc[1])/h,np.log(ww/dw),np.log(hh/dh),score,(frame-f)/fps]
        history.append(arr);lengths.append(len(past))
    return [(int(i),int(j)) for i,j in pairs],np.asarray(base,dtype=np.float32).reshape(-1,15),np.asarray(history,dtype=np.float32).reshape(-1,HISTORY,6),np.array(lengths,dtype=np.int64),ov
