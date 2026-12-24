"""Three actual new-MLP CLEAR switches; reconstruct its five observed inputs offline."""
from pathlib import Path
import json,csv,collections,os
os.environ['MPLCONFIGDIR']='/private/tmp/five_position_cases_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np,torch
import settings_five as s
from collect_five import owner
from features_five import vector
from network_five import load

def main():
    torch.set_num_threads(1);model,_=load(s.OUT/'models/s20261201/best.pt');model.eval().requires_grad_(False);candidates=[];datasets={}
    for phase in ['validation','evaluation']:
        matches=list(csv.DictReader((s.OUT/'tracking'/phase/'CLEAR_matches.csv').open()));method='s20261201_r640_MLP'
        for scene,info in s.split(phase).items():
            a=np.loadtxt(s.OUT/'tracking'/phase/'MOT17/trackers'/method/'data'/f'{scene}.txt',delimiter=',',ndmin=2);z=np.load(s.cache_path(phase,scene));gt=np.loadtxt(s.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);rows=[r for r in matches if r['variant']==method and r['sequence']==scene];byGT={}
            for r in rows:byGT.setdefault(int(r['gt_id']),[]).append(r)
            datasets[(phase,scene)]=(a,z,gt,info)
            for gid,seq in byGT.items():
                seq.sort(key=lambda r:int(r['frame']))
                for i,r in enumerate(seq):
                    if r['IDSW']!='True' or int(r['frame'])<16:continue
                    f=int(r['frame']);old=int(seq[i-1]['track_id']);hist=a[(a[:,1]==old)&(a[:,0]<f)];hist=hist[np.argsort(hist[:,0])]
                    if len(hist)<5 or f-int(hist[-1,0])>8:continue
                    candidates.append(dict(phase=phase,scene=scene,GT_id=gid,frame=f,old_track=old,new_track=int(r['track_id']),previous_GT_match_frame=int(seq[i-1]['frame'])))
    candidates.sort(key=lambda r:(r['scene'],r['frame'],r['GT_id']));selected=[];used=set()
    for phase in ['validation','evaluation','validation']:
        pool=[r for r in candidates if r['phase']==phase and (r['phase'],r['scene'],r['GT_id']) not in used]
        if len(selected)==2:
            alternative=[r for r in pool if r['scene'] not in {x['scene'] for x in selected}]
            if alternative:pool=alternative
        assert pool;c=dict(pool[0]);c['case']=f'P{len(selected)+1}';selected.append(c);used.add((c['phase'],c['scene'],c['GT_id']))
    output=[]
    for c in selected:
        a,z,gt,info=datasets[(c['phase'],c['scene'])];f=c['frame'];hist=a[(a[:,1]==c['old_track'])&(a[:,0]<f)];hist=hist[np.argsort(hist[:,0])][-5:];entries=[];labels=[]
        for row in hist:
            ff=int(row[0]);raw=z['boxes'][z['offsets'][ff-1]:z['offsets'][ff]].astype(float);keys=np.array([[x,y,x2-x,y2-y,score] for x,y,x2,y2,score in raw]);hits=np.flatnonzero(np.all(keys==row[2:7],axis=1));assert len(hits)>=1;box=raw[hits[0],:4];entries.append((ff,box,float(row[6])));original=info['first_original_frame']+ff-1;labels.append(owner(box,gt[gt[:,0]==original]))
        x,last,wh=vector(entries,f,info['fps'])
        with torch.no_grad():delta=model(torch.from_numpy(x)[None]).numpy()[0]
        pred=last+wh*delta;original=info['first_original_frame']+f-1;gr=gt[(gt[:,0]==original)&(gt[:,1]==c['GT_id'])][0];gb=gr[2:6].copy();gb[2:]+=gb[:2];current=a[(a[:,0]==f)&(a[:,1]==c['new_track'])][0,2:6].copy();current[2:]+=current[:2];points=np.array([(e[1][:2]+e[1][2:])/2 for e in entries]);im=plt.imread(s.DATA/c['scene']/'img1'/f'{original:06d}.jpg');fig,ax=plt.subplots(figsize=(8,5.5));ax.imshow(im);ax.add_patch(Rectangle(gb[:2],*(gb[2:]-gb[:2]),fill=False,color='#13a77b',lw=2,label=f'GT{c["GT_id"]} annotation'));ax.add_patch(Rectangle(current[:2],*(current[2:]-current[:2]),fill=False,color='#cb5870',lw=2,label=f'New matched T{c["new_track"]}'));ax.plot(points[:,0],points[:,1],'o-',color='#dfa12f',label=f'Previous T{c["old_track"]}:5observed centres');ax.scatter(*pred,marker='X',s=130,color='#1a91b2',label='Reconstructed MLP centre');bounds=np.vstack((gb[:2],gb[2:],points,pred));lo=bounds.min(0)-70;hi=bounds.max(0)+70;ax.set_xlim(max(0,lo[0]),min(im.shape[1],hi[0]));ax.set_ylim(min(im.shape[0],hi[1]),max(0,lo[1]));ax.set_title(f'{c["case"]} | {c["scene"]} original frame{original}\nActual CLEAR switch T{c["old_track"]} -> T{c["new_track"]}');ax.axis('off');ax.legend(fontsize=8,loc='lower left');fig.tight_layout();fig.savefig(s.OUT/f'{c["case"]}_switch.png',dpi=160);plt.close(fig)
        output.append(dict(**c,original_frame=original,actual_runtime_elapsed=f-entries[-1][0],GT_match_gap=f-c['previous_GT_match_frame'],five_source_frames=[e[0] for e in entries],five_source_GT_owners=labels,source_matches_clean_training_owner_rule=labels[0] is not None and all(g==labels[0] for g in labels),all_source_owners_target_GT=all(g==c['GT_id'] for g in labels),input16=x.tolist(),last_observed_centre=last.tolist(),source_WH=wh.tolist(),predicted_normalized_displacement=delta.tolist(),predicted_centre=pred.tolist(),current_GT_centre=((gb[:2]+gb[2:])/2).tolist(),GT_visibility=float(gr[8]),source='fixedfirstseed clippedMLP;earliest eligible actualswitch byphase/scene,not performance sample',GT_for_labels_display_only=True))
    s.save(s.OUT/'new_model_cases.json',output);print('THREE NEW MODEL IDSW CASES COMPLETE',[(r['case'],r['five_source_GT_owners']) for r in output])
if __name__=='__main__':main()
