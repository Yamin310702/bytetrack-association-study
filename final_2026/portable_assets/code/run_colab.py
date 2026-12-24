"""Relocatable V138/official ByteTrack benchmark. No training, no GT at inference."""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ.setdefault(name,'1')
os.environ.setdefault('YOLO_CONFIG_DIR','/tmp/v138_yolo')
os.environ['YOLO_AUTOINSTALL']='false'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, csv, json, hashlib, time, sys, types, platform, gc, subprocess
from types import SimpleNamespace
import numpy as np
import torch
import cv2
import psutil
from model82 import load as load_motion
from fusion import load as load_rank
from model95 import load as load_base
from model137 import load as load_person
from tracker84 import Tracker
from decoder96 import Decoder, snapshot, export
from collect127 import Replica
from stream125 import Stream
from age125 import extended_inputs, add_metadata
from features129 import Context
import encoder
from ultralytics.utils.nms import non_max_suppression

ROOT=Path(__file__).resolve().parent.parent
MANIFEST=json.loads((ROOT/'manifest.json').read_text())

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def timed(device,fn):
    sync(device);start=time.perf_counter_ns();out=fn();sync(device)
    return out,(time.perf_counter_ns()-start)/1e6

def official_modules():
    folder=ROOT/'code/official_vendor'
    for name in ['yolox','yolox.tracker']:
        m=types.ModuleType(name);m.__path__=[str(folder)];sys.modules[name]=m
    loaded={}
    for name in ['kalman_filter','basetrack','matching','byte_tracker']:
        path=folder/(name+'.py');source=path.read_text().replace('dtype=np.float)','dtype=float)').replace('dtype=np.float,','dtype=float,')
        m=types.ModuleType('yolox.tracker.'+name);m.__file__=str(path);m.__package__='yolox.tracker';sys.modules[m.__name__]=m
        setattr(sys.modules['yolox.tracker'],name,m);exec(compile(source,str(path),'exec'),m.__dict__);loaded[name]=m
    return loaded

OFFICIAL=official_modules()

def prepare(path):
    image=cv2.imread(str(path))
    if image is None: raise FileNotFoundError(path)
    h,w=image.shape[:2];r=min(640/h,640/w);rw,rh=round(w*r),round(h*r);left,top=(640-rw)//2,(640-rh)//2
    canvas=np.full((640,640,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh))
    x=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255
    return image,x,dict(w=w,h=h,sx=rw/w,sy=rh/h,left=left,top=top)

def detect(model,x,tr,device):
    raw=model.detector(x.to(device));feature=model.features[0].detach().clone()
    pred=raw[0] if isinstance(raw,(tuple,list)) else raw
    # NMS receives CUDA predictions on CUDA runs. Final boxes leave GPU only for CPU tracking.
    d=non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0]
    a=d[:,:5].cpu().numpy().copy()
    a[:,[0,2]]=(a[:,[0,2]]-tr['left'])/tr['sx'];a[:,[1,3]]=(a[:,[1,3]]-tr['top'])/tr['sy']
    a[:,[0,2]]=np.clip(a[:,[0,2]],0,tr['w']);a[:,[1,3]]=np.clip(a[:,[1,3]],0,tr['h'])
    return a[(a[:,2:4]>a[:,:2]).all(1)],feature

def appearance(model,image,boxes,device):
    result=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
    for k,a in enumerate(boxes):
        crop=encoder.crop(image,a[:4])
        if crop is not None:valid.append(k);inputs.append(encoder.preprocess(crop))
    for start in range(0,len(inputs),64):
        batch=torch.stack(inputs[start:start+64]).to(device)
        result[valid[start:start+64]]=torch.nn.functional.normalize(model(batch),dim=1).cpu().numpy()
    return result

def corrections(model,tracker,maps,current,tr,fps,device):
    f=tracker.frame+1
    tracks=[q for q in tracker.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4 and q.last_seen in maps]
    if not tracks:return {}
    frames=sorted({q.last_seen for q in tracks});past=torch.cat([maps[f] for f in frames])
    ix=torch.tensor([frames.index(q.last_seen) for q in tracks],device=device)
    boxes=np.stack([q.box for q in tracks]).astype(np.float32);norm=boxes.copy()
    norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/640
    norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/640
    dt=torch.tensor([(f-q.last_seen)/fps for q in tracks],dtype=torch.float32,device=device)
    delta=model.motion_from_p3(past,current,torch.tensor(norm,device=device),dt,ix).cpu().numpy()
    result={}
    for q,dis,box in zip(tracks,delta,boxes):
        neural=(box[:2]+box[2:])/2+dis*(box[2:]-box[:2]);kf=(q.filter.F@q.filter.x)[:2]
        result[q.id]=.75*kf+.25*neural
    return result

class Guard(torch.nn.Module):
    """Original V138 formula; every neural head AND fusion tensor op on device."""
    def __init__(self,base,person,bias,device):
        super().__init__();self.base=base.to(device);self.person=person.to(device);self.bias=bias;self.device=device;self.queries=[];self.position=0
    def bind(self,queries):self.queries=queries;self.position=0
    def forward(self,pair,query):
        q=self.queries[self.position];self.position+=1
        score,no=self.base(pair.to(self.device),query.to(self.device))
        x=torch.tensor(q['context'],device=self.device)[None];s=torch.tensor(q['source'],device=self.device)[None]
        z=self.person.continuity_logit(x,s);person=self.person.identity_logit(x)
        prior=score-4*z.sigmoid();fused=score-4*(z-person.tanh()).sigmoid()
        guarded=torch.where(prior-no[:,None]-self.bias<=0,torch.minimum(fused,prior),fused)
        return guarded.cpu(),no.cpu()

class Own:
    def __init__(self,scene,fps,seed,rank,device):
        self.device=device;self.seed=seed;self.maps={};self.captured={}
        def scorer(p,q):
            a,b=rank(torch.from_numpy(p).to(device),torch.from_numpy(q).to(device))
            return a.cpu().numpy(),b.cpu().numpy()
        self.tracker=Tracker(fps,'Learned',scorer,max_low_gap=4,gate_mode='baseline')
        self.stream=Stream(fps);self.stream.max_source_missed=int(2*fps)
        self.replica=Replica(fps);self.context=Context(fps)
        bp=next(r['path'] for r in MANIFEST['models'] if r['seed']==seed and r['scene']==scene)
        pp=next(r['path'] for r in MANIFEST['trained_models'] if r['seed']==seed and r['scene']==scene)
        base,_=load_base(ROOT/bp);person,_=load_person(ROOT/pp)
        bias=MANIFEST['biases'][str(seed)];self.guard=Guard(base,person,bias,device).eval().requires_grad_(False)
        self.decoder=Decoder({seed:self.guard},{seed:bias})
        def observe(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
            if stage=='high':self.captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
            return reward,allowed
        self.tracker.memory_policy=observe

    def update(self,f,d,v,model,feature,tr,fps):
        device=self.device;t=self.tracker
        centres,motion_ms=timed(device,lambda:corrections(model,t,self.maps,feature,tr,fps,device))
        start=time.perf_counter_ns();pre=[snapshot(q) for q in t.tracks];self.captured.clear();pre_ms=(time.perf_counter_ns()-start)/1e6
        out,raw_ms=timed(device,lambda:np.asarray(t.update(d,v,centres)).reshape(-1,7))
        events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events)
        def relink():
            hi=self.captured.get('high');ap,apr=self.replica.before(f,fr,hi)
            fx,hx=extended_inputs(fr,hi,ap,apr)
            qs=add_metadata(self.stream.queries(fx,hx,d,v),fx['pre'],f)
            qs=self.context.queries(qs,d,v,f);self.guard.bind(qs)
            final=self.decoder.apply(f,out,qs)[self.seed]
            self.stream.step(events,d,v);self.context.step(events,d,v);self.replica.after(f,events,d)
            self.decoder.actions=[];self.decoder.decisions=[];self.decoder.collisions=[];t.events=[]
            return final,len(qs),sum(len(q['candidates']) for q in qs)
        (final,nq,npairs),rel_ms=timed(device,relink)
        self.maps[f]=feature;self.maps={ff:z for ff,z in self.maps.items() if f-ff<=5}
        return final,dict(motion_ms=motion_ms,raw_tracker_ms=raw_ms,relink_ms=pre_ms+rel_ms,queries=nq,candidates=npairs)

def environment(device):
    import ultralytics,torchvision,scipy
    value=dict(platform=platform.platform(),python=sys.version,torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__,ultralytics=ultralytics.__version__,device=str(device),threads=torch.get_num_threads(),CUDA_available=torch.cuda.is_available(),CUDA_runtime=torch.version.cuda,precision='float32; TF32 disabled; no AMP',CPU_policy='one Torch/OpenCV thread; environment BLAS thread caps')
    if torch.cuda.is_available():
        value.update(GPU=torch.cuda.get_device_name(0),GPU_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        try:value['nvidia_smi']=subprocess.check_output(['nvidia-smi'],text=True)
        except Exception as e:value['nvidia_smi_error']=str(e)
    return value

def module_inventory(model,rank,enc,own):
    rows=[]
    for name,m in [('YOLO_and_motion',model),('association_ranker',rank),('OSNet',enc),('relink_guard',None if own is None else own.guard)]:
        if m is not None:rows.append(dict(name=name,devices=sorted({str(p.device) for p in m.parameters()}),parameters=sum(p.numel() for p in m.parameters()),all_frozen=not any(p.requires_grad for p in m.parameters())))
    return rows

def warm_operators(model,rank,enc,own,device):
    """Warm neural kernels without advancing any track, alias or image stream."""
    with torch.inference_mode():
        x=torch.zeros((1,3,640,640),device=device)
        for _ in range(2): model.detector(x)
        feature=model.features[0].detach()
        model.motion_from_p3(feature,feature,torch.tensor([[.2,.2,.4,.6]],device=device),torch.tensor([.1],device=device))
        if enc is not None:
            for batch in [1,8,16,32,64]: enc(torch.zeros((batch,3,256,128),device=device))
        if rank is not None:rank(torch.zeros((2,4,18),device=device),torch.zeros((2,9),device=device))
        if own is not None:
            own.guard.bind([dict(context=np.zeros((4,64),np.float32),source=np.zeros((4,18),np.float32))])
            own.guard(torch.zeros((1,4,26)),torch.zeros((1,12)))
            own.guard.bind([])
    sync(device)

def run(args):
    device=torch.device('cuda:0' if args.device=='cuda' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Colab: Runtime > Change runtime type > T4 GPU.')
    if device.type not in ['cpu','cuda']:raise ValueError('Use cpu or cuda')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(20261203);np.random.seed(20261203)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20261203);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    # grid_sample inference uses no backward pass; no training in this notebook.
    torch.use_deterministic_algorithms(True)
    out=Path(args.out).resolve()
    if (out/'STARTED.json').exists():raise FileExistsError(f'{out}: use a new run folder; never overwrite a measured pass')
    out.mkdir(parents=True,exist_ok=True)
    scenes=args.scenes.split(',') if args.scenes else MANIFEST['scenes']
    if not set(scenes)<=set(MANIFEST['scenes']):raise ValueError('Only packaged MOT17-04/05/11 are authorized here')
    seeds=[int(x) for x in args.seeds.split(',')]
    if not set(seeds)<=set(MANIFEST['seeds']):raise ValueError('Unknown seed')
    methods=['Official_ByteTrack']+[f'V138_s{s}' for s in seeds]
    if args.method!='all':methods=[args.method];assert methods[0] in ['Official_ByteTrack']+[f'V138_s{s}' for s in seeds]
    code_hashes={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'code').rglob('*.py')}
    plan=dict(vars(args));plan.update(scenes=scenes,seeds=seeds,methods=methods,GT_used_in_forward=False,training=False,tuning=False,excluded=MANIFEST['excluded'],manifest_sha256=digest(ROOT/'manifest.json'),code_hashes=code_hashes,
        input_mode_description='Fresh YOLO+CUDA NMS and OSNet every frame' if args.mode=='fresh' else 'Fixed cached boxes AND descriptors; fresh YOLO/P3 each frame; OSNet not charged/run',
        timing='Independent method passes, per-frame synchronized wall-clock pipeline and components; image IO and device transfers included; exports, hashing, metrics and disk logging excluded. First warmup frames excluded per scene. Model loading excluded. GPU and CPU compare same machine/session; fresh mode may have numeric input differences. Full pipelines are measured, not component-sum estimates.',
        memory='Per-method independent subprocess, one method per command recommended. CUDA reset_peak_memory_stats per scene after model load; peak allocated and reserved include live models and tensors, not CPU RAM. RSS sampled, not true CPU peak. No nvidia-smi utilization inflation.')
    save(out/'STARTED.json',plan);save(out/'environment.json',environment(device));save(out/'plan_lock.json',dict(plan_sha256=digest(out/'STARTED.json')))
    model,_=load_motion(ROOT/MANIFEST['checkpoint']);model.to(device).eval().requires_grad_(False)
    own_needed=any(m.startswith('V138') for m in methods)
    rank=load_rank(ROOT/MANIFEST['rank_checkpoint'])[0].to(device).eval().requires_grad_(False) if own_needed else None
    enc=encoder.build().to(device).eval().requires_grad_(False) if own_needed and args.mode=='fresh' else None
    model_hashes={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'models').rglob('*') if p.is_file()}
    all_times=[];memory=[];locked=[];inventories=[];layout={};equivalence=[];input_digests=[];run_start=time.monotonic()
    for method in methods:
        seed=int(method.split('_s')[-1]) if method.startswith('V138') else None
        for inp in MANIFEST['inputs']:
            seq=inp['scene']
            if seq not in scenes:continue
            N=min(inp['frames'],args.max_frames) if args.max_frames else inp['frames'];fps=inp['fps']
            if N<=args.warmup:raise ValueError('max_frames must exceed warmup')
            layout[seq]=dict(validation_frames=N)
            cache=None
            if args.mode=='fixed':
                with np.load(ROOT/inp['cache']) as z:cache={k:z[k].copy() for k in ['boxes','reid','offsets']}
            OFFICIAL['basetrack'].BaseTrack._count=0
            official=OFFICIAL['byte_tracker'].BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps) if seed is None else None
            own=Own(seq,fps,seed,rank,device) if seed is not None else None
            inventory=module_inventory(model,rank,enc,own);inventories.append(dict(method=method,scene=seq,modules=inventory))
            assert all(r['all_frozen'] and r['devices']==[str(device)] for r in inventory)
            warm_operators(model,rank,enc,own,device)
            gc.collect()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            rows=[];det_hash=hashlib.sha256();vec_hash=hashlib.sha256()
            for f in range(1,N+1):
                sync(device);frame_start=time.perf_counter_ns()
                (image,x,tr),prep_ms=timed(device,lambda:prepare(ROOT/inp['images']/f'{f:06d}.jpg'))
                with torch.inference_mode():
                    (fresh,feature),det_ms=timed(device,lambda:detect(model,x,tr,device))
                    if cache is None:d=fresh
                    else:a,b=cache['offsets'][f-1:f+1];d=cache['boxes'][a:b]
                    app_ms=0.;v=None
                    if own is not None:
                        if cache is None:v,app_ms=timed(device,lambda:appearance(enc,image,d,device))
                        else:v=cache['reid'][a:b]
                        (final,parts),tracking_ms=timed(device,lambda:own.update(f,d,v,model,feature,tr,fps))
                    else:
                        def step():return official.update(d.copy(),[tr['h'],tr['w']],[tr['h'],tr['w']])
                        final,tracking_ms=timed(device,step)
                        parts=dict(motion_ms=0.,raw_tracker_ms=tracking_ms,relink_ms=0.,queries=0,candidates=0)
                sync(device);pipeline_ms=(time.perf_counter_ns()-frame_start)/1e6
                # Output construction, hashing, logs and metrics are outside pipeline timing.
                if own is not None:rows.extend(export(final))
                else:rows.extend([[f,q.track_id,*q.tlwh,q.score,-1,-1,-1] for q in final])
                det_hash.update(np.asarray(d.shape,dtype=np.int64).tobytes());det_hash.update(d.tobytes())
                if v is not None:vec_hash.update(np.asarray(v.shape,dtype=np.int64).tobytes());vec_hash.update(v.tobytes())
                all_times.append(dict(method=method,scene=seq,frame=f,in_summary=f>args.warmup,device=str(device),input_mode=args.mode,prep_ms=prep_ms,YOLO_NMS_ms=det_ms,OSNet_ms=app_ms,tracking_only_ms=tracking_ms,pipeline_wall_ms=pipeline_ms,**parts))
                if f==1 or f%100==0 or f==N:
                    memory.append(dict(method=method,scene=seq,frame=f,RSS_sample_bytes=psutil.Process().memory_info().rss,
                        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
                        CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0))
                    print(method,seq,f,'/',N,'elapsed_s',round(time.monotonic()-run_start),flush=True)
            path=out/'tracking/full/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
            prediction_hash=digest(path);save(path.with_suffix('.json'),dict(prediction_sha256=prediction_hash,GT_runtime=False))
            locked.append(dict(path=str(path.relative_to(out)),sha256=prediction_hash))
            ref=np.loadtxt(ROOT/'reference'/method/f'{seq}.txt',delimiter=',',ndmin=2);ref=ref[ref[:,0]<=N]
            got=np.asarray(rows,dtype=float).reshape(-1,10)
            equivalence.append(dict(method=method,scene=seq,exact_CPU_archive_array=bool(np.array_equal(got,ref)),rows=len(got),reference_rows=len(ref),input_mode=args.mode))
            input_digests.append(dict(method=method,scene=seq,frames=N,detection_stream_sha256=det_hash.hexdigest(),appearance_stream_sha256=vec_hash.hexdigest() if own is not None else None))
            write(out/'timing_trace.csv',all_times);write(out/'memory_samples.csv',memory);write(out/'archive_comparison.csv',equivalence);save(out/'input_streams.json',input_digests)
            save(out/'device_inventory.json',inventories)
            del own,official,cache
            gc.collect()
    assert model_hashes=={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'models').rglob('*') if p.is_file()}
    assert code_hashes=={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'code').rglob('*.py')}
    save(out/'methods.json',methods);save(out/'layout.json',dict(full=layout))
    # Official and every own pass must have exactly the same detections within this run.
    for scene in scenes:
        streams=[r['detection_stream_sha256'] for r in input_digests if r['scene']==scene]
        assert len(set(streams))==1,(scene,'Detection streams differ between method passes')
    save(out/'COMPLETE.json',dict(files=locked,weights_unchanged=True,codes_unchanged=True,all_NN_on_selected_device=True,all_scopes_registered=True,predictions_locked_before_GT=True,seconds=time.monotonic()-run_start))
    print('COMPLETE',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--mode',choices=['fresh','fixed'],default='fresh');p.add_argument('--out',required=True)
    p.add_argument('--scenes',default='');p.add_argument('--seeds',default=str(MANIFEST['primary_seed']))
    p.add_argument('--method',default='all');p.add_argument('--max-frames',type=int,default=0);p.add_argument('--warmup',type=int,default=10)
    run(p.parse_args())
