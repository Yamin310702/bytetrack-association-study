"""Single fixed shared forward, baseline/untrained/BCE/CE own-tracker rollouts."""
import ce_config as q
from ce_tracker import tracker_class
from ce_network import Matcher
import json,csv,torch,numpy as np
from pathlib import Path
import contexts,runtime

def main(phase):
    plan=q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);q.old.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    frozen=json.loads((q.OUT/'checkpoints_frozen.json').read_text());networks={}
    torch.manual_seed(q.SEEDS[0]);networks['untrained']=Matcher().eval().requires_grad_(False)
    for seed in q.SEEDS:
        for arm in q.ARMS:
            name=f'{arm}_s{seed}';path=q.OUT/'models'/name/'best.pt';assert q.digest(path)==frozen[name]
            n=Matcher();n.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict']);networks[name]=n.eval().requires_grad_(False)
    m,_=q.c.load(Path(plan['checkpoint']['path']));m.eval().requires_grad_(False);T=tracker_class();root=q.OUT/'tracking'/phase
    assert q.digest(Path(plan['checkpoint']['path']))==plan['checkpoint']['sha256'];assert q.digest(q.SOURCE)==plan['source_sha256']
    def score(a,b):return m.identity_logits(torch.from_numpy(a)[:,None,:],torch.from_numpy(b)[None,:,:]).cpu().numpy()
    methods=['baseline']+list(networks);audits=[]
    for scene,info in q.c.split(phase).items():
        trackers={name:T(info['fps'],.2,score) for name in methods};history={name:{} for name in methods};exports={name:[] for name in methods};maps={}
        for name,t in trackers.items():t.neural=networks.get(name);t.nn_audits=[]
        cache=np.load(q.c.OUT/'tracking'/phase/'detections/s20261202_r640'/f'{scene}.npz')
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1;tensor,tr=q.old.letterbox(q.c.DATA/scene/'img1'/f'{original:06d}.jpg',640)
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=q.old.decode(pred,tr,.1)
                np.testing.assert_array_equal(boxes,cache['boxes'][cache['offsets'][frame-1]:cache['offsets'][frame]])
                norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/640;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/640
                vectors=m.descriptors(p3,torch.from_numpy(norm).float()).numpy() if len(boxes) else np.empty((0,64),np.float32)
                for name,t in trackers.items():
                    center,_=runtime.correction_centers(m,t,history[name],maps,p3,q.old.virtual320(tr,640),info['fps'],1.)
                    out=t.update(boxes,vectors,center);contexts.observe(t,boxes,history[name])
                    for f,tid,x,y,x2,y2,s in out:exports[name].append([f,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
                maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
            if frame%150==0:print(phase,scene,frame,flush=True)
        for name in methods:
            path=root/'MOT17/trackers'/name/'data'/f'{scene}.txt';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(exports[name])
            q.save(path.with_suffix('.json'),dict(prediction_sha256=q.digest(path),checkpoint_sha256=plan['checkpoint']['sha256'],matching_checkpoint=frozen.get(name)))
            audits.append(dict(scene=scene,variant=name,neural_queries=len(trackers[name].nn_audits),local_no_match_wins=sum(r['no_match_wins'] for r in trackers[name].nn_audits),outputs=len(exports[name])))
            if name=='baseline':np.testing.assert_array_equal(np.asarray(exports[name]),np.loadtxt(q.c.OUT/'tracking'/phase/'MOT17/trackers/s20261202_r640_g020/data'/f'{scene}.txt',delimiter=','))
    q.write(root/'neural_audit.csv',audits);q.save(root/'inference.json',dict(methods=methods,baseline_exact_V12=True,all_detections_exact_V12=True,all_matching_hashes=frozen,GT_used=False));print(phase,'TRACKING COMPLETE',flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);main(p.parse_args().phase)
