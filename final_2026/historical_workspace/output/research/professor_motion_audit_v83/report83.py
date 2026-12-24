from pathlib import Path
import json,csv,os,collections
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/v83_mpl')
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;R=H/'results';ROOT=H.parent
read=lambda f:list(csv.DictReader(f.open()))
write=lambda name,rr: csv_write(R/name,rr)
def csv_write(path,rr):
 if not rr:return
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
p=json.loads((R/'plan.json').read_text());q=read(R/'paired_centres.csv');models=['official_KF_shadow','own_KF','neural','blend'];names=['Official KF (common history)','Own KF','Neural image-conditioned','Actual V82 blend'];colors=['#3e79aa','#8d939a','#c8914e','#087c70'];stats=[]
for scene in p['scenes']+['ALL_PAIRED']:
 rr=[r for r in q if scene=='ALL_PAIRED' or r['scene']==scene]
 for m in models:
  if not rr:continue
  ex=np.array([float(r[m+'_err_x']) for r in rr]);ey=np.array([float(r[m+'_err_y']) for r in rr]);px=np.hypot(ex,ey);wh=np.array([float(r[m+'_EPE_WH']) for r in rr]);stats.append(dict(scene=scene,model=m,queries=len(rr),unique_GT_frames=len({(r['scene'],r['gt_id'],r['frame']) for r in rr}),MAE_x_px=float(np.abs(ex).mean()),MAE_y_px=float(np.abs(ey).mean()),RMSE_2D_px=float(np.sqrt((px**2).mean())),mean_EPE_px=float(px.mean()),median_EPE_px=float(np.median(px)),mean_EPE_WH=float(wh.mean()),RMSE_2D_WH=float(np.sqrt((wh**2).mean())),p90_EPE_WH=float(np.percentile(wh,90))))
write('prediction_metrics.csv',stats)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,3.7),layout='constrained')
for ax,key,title in zip(axes,['mean_EPE_WH','RMSE_2D_WH'],['Mean centre distance / source WH','RMSE of normalized centre error']):
 vals=[next(r[key] for r in stats if r['scene']=='ALL_PAIRED' and r['model']==m) for m in models];bars=ax.bar(range(4),vals,color=colors);ax.bar_label(bars,fmt='%.4f',padding=4);ax.set_xticks(range(4),['Official KF\nshadow','Own KF','Neural\nimage-conditioned','V82\nblend'],fontsize=9);ax.set_title(title);ax.set_ylim(0,max(vals)*1.25)
fig.suptitle(f'Pre-association centre error on {len(q)} clean recent-history queries only',fontsize=14);fig.savefig(R/'prediction_errors.png',dpi=185);plt.close(fig)
selections=[]
for scene in p['scenes']:
 rr=[r for r in q if r['scene']==scene]
 if not rr:continue
 counts=collections.Counter((r['gt_id'],r['track_id']) for r in rr);gid,tid=sorted(counts,key=lambda k:(-counts[k],int(k[0]),int(k[1])))[0];rows=sorted([r for r in rr if (r['gt_id'],r['track_id'])==(gid,tid)],key=lambda r:int(r['frame']));start=min(int(r['frame']) for r in rows);stop=max(int(r['frame']) for r in rows);gt=np.loadtxt(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'gt/gt.txt',delimiter=',',ndmin=2);gg=gt[(gt[:,1]==int(gid))&(gt[:,0]>=start)&(gt[:,0]<=stop)&(gt[:,6]!=0)&(gt[:,7]==1)];gx=gg[:,2]+gg[:,4]/2;gy=gg[:,3]+gg[:,5]/2;cuts=np.flatnonzero(np.diff(gg[:,0])>1)+1;gtframe=np.insert(gg[:,0].astype(float),cuts,np.nan);gx=np.insert(gx,cuts,np.nan);gy=np.insert(gy,cuts,np.nan);ff=np.array([int(r['frame']) for r in rows]);fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained');axes[0].plot(gtframe,gx,'k-',lw=2,label='GT centre');axes[1].plot(gtframe,gy,'k-',lw=2);axes[2].plot(gx,gy,'k-',lw=2)
 for m,name,col in zip(models,names,colors):
  xx=np.array([float(r[m+'_x']) for r in rows]);yy=np.array([float(r[m+'_y']) for r in rows]);axes[0].scatter(ff,xx,s=22,label=name,color=col,alpha=.8);axes[1].scatter(ff,yy,s=22,color=col,alpha=.8);axes[2].scatter(xx,yy,s=22,color=col,alpha=.8)
 axes[0].set(xlabel='Original frame',ylabel='Centre x (px)',title='x vs frame');axes[1].set(xlabel='Original frame',ylabel='Centre y (px)',title='y vs frame');axes[2].set(xlabel='x (px)',ylabel='y (px)',title='Image-plane trajectory (y down)');axes[2].invert_yaxis();axes[0].legend(fontsize=7,frameon=False);fig.suptitle(f'{scene} | GT {gid}, V82 track {tid} | {len(rows)} queried predictions (not all frames)',fontsize=13);fig.savefig(R/f'trajectory_{scene[6:8]}.png',dpi=185);plt.close(fig);selections.append(dict(scene=scene,GT=gid,V82_track=tid,query_count=len(rows),first_frame=start,last_frame=stop,rule='most paired queries; tie by lowest GT/track ID; not chosen by improvement'))
(R/'trajectory_selection.json').write_text(json.dumps(selections,indent=2));bench=read(R/'module_benchmark.csv');fig,ax=plt.subplots(figsize=(10,3.6),layout='constrained')
for m,name,col in [('official_KF_predict','Official KF predict','#3e79aa'),('own_KF_predict','Own KF predict','#8d939a'),('motion_ROI_head','ROI + motion head (no YOLO)','#087c70')]:
 rr=[r for r in bench if r['module']==m];ax.plot([int(r['queries']) for r in rr],[float(r['median_ms']) for r in rr],'-o',label=name,color=col)
ax.set(xlabel='Number of track queries',ylabel='Median batch latency (ms, log scale)',title='Prediction-module timing | CPU 1 thread | 25 repeats after 5 warmups',yscale='log');ax.legend(frameon=False);ax.grid(alpha=.15);fig.savefig(R/'module_time.png',dpi=185);plt.close(fig)
traces=read(R/'timing_trace.csv');official=read(R/'official_timing.csv');timing=[]
for scene in p['scenes']+['ALL']:
 rr=[r for r in traces if scene=='ALL' or r['scene']==scene]
 for key in ['YOLO_P3_decode_ms','motion_correction_ms','tracker_cached_appearance_ms','fresh_OSNet_ms','fresh_components_total_ms']:
  vals=[float(r[key]) for r in rr if r[key]!=''];timing.append(dict(scene=scene,component=key,frames=len(vals),median_ms=float(np.median(vals)),mean_ms=float(np.mean(vals)),p90_ms=float(np.percentile(vals,90))))
 for typ in ['E4','Joint']:
  vals=[float(r['tracker_ms']) for r in official if (scene=='ALL' or r['scene']==scene) and r['model']==typ];timing.append(dict(scene=scene,component='Official_'+typ+'_tracker_cached',frames=len(vals),median_ms=float(np.median(vals)),mean_ms=float(np.mean(vals)),p90_ms=float(np.percentile(vals,90))))
write('timing_summary.csv',timing);metrics=read(R/'tracking/validation/combined_metrics.csv');order=['Official_E4','V71','Official_Joint','joint_detector','joint_motion'];rows=[next(r for r in metrics if r['variant']==m+f'_s{p["seed"]}') for m in order];write('official_comparison.csv',rows);fig,axes=plt.subplots(1,2,figsize=(12,3.6),layout='constrained')
for ax,key in zip(axes,['IDF1','IDSW']):
 vals=[float(r[key]) for r in rows];bars=ax.bar(range(5),vals,color=['#adbccc','#8d939a','#3e79aa','#9988b6','#087c70']);ax.bar_label(bars,fmt='%.2f' if key=='IDF1' else '%.0f',padding=3);ax.set_xticks(range(5),['Official\nE4','Own V71\nE4','Official\nJoint det.','Own V82\nmotion OFF','Own V82\nmotion ON'],fontsize=8);ax.set_title(key+(' up' if key=='IDF1' else ' down'));ax.set_ylim(0,max(vals)*1.25)
fig.suptitle('Pinned official association control on the SAME YOLOv8 detections; not paper benchmark',fontsize=13);fig.savefig(R/'official_comparison.png',dpi=185);plt.close(fig)
whole=[r for r in stats if r['scene']=='ALL_PAIRED'];mean={r['model']:r['mean_EPE_WH'] for r in whole};blendwin=sum(float(r['blend_EPE_WH'])<float(r['own_KF_EPE_WH']) for r in q);summary=dict(paired_queries=len(q),unique_GT_frames=len({(r['scene'],r['frame'],r['gt_id']) for r in q}),mean_EPE_WH=mean,blend_closer_than_ownKF_queries=blendwin,exclusions=json.loads((R/'query_exclusions.json').read_text()),scope='Selected operational clean-history short-gap queries, not allGT or all occlusion episodes. Neural uses currentimage; KFs past-only. Official KFshadow is counterfactual, not official association output.',best_official_comparison_IDF1=max(rows,key=lambda r:float(r['IDF1']))['variant'],timing_sample_full_components_frames=sum(r['fresh_components_total_ms']!='' for r in traces),paper_full_YOLOX_not_reproduced=True,no_training=True,no_independent_test=True);(R/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
# Separately evaluate final exported centres AFTER association, on CLEAR-matched outputs only.
# These are detector-box centres, not the neural pre-association predictions above.
allmatches=read(ROOT/'shared_feature_joint_v82/results/tracking/validation/CLEAR_matches.csv');outputstats=[]
for scene in p['scenes']:
 matches=[r for r in allmatches if r['sequence']==scene and r['variant']==f'joint_motion_s{p["seed"]}'];pred=np.loadtxt(ROOT/'shared_feature_joint_v82/results/tracking/validation/MOT17/trackers'/f'joint_motion_s{p["seed"]}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);lookup={(int(r[0]),int(r[1])):r for r in pred};gt=np.loadtxt(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'gt/gt.txt',delimiter=',',ndmin=2);truth={(int(r[0]),int(r[1])):r for r in gt};pairs=[]
 for r in matches:
  local=int(r['frame']);tid=int(r['track_id']);gid=int(r['gt_id']);f=local+p['boundaries'][scene];out=lookup[local,tid];g=truth[f,gid];oc=out[2:4]+out[4:6]/2;gc=g[2:4]+g[4:6]/2;pairs.append(dict(frame=f,GT=gid,track=tid,out_x=oc[0],out_y=oc[1],gt_x=gc[0],gt_y=gc[1],error=np.linalg.norm(oc-gc)))
 vals=np.array([r['error'] for r in pairs]);outputstats.append(dict(scene=scene,matched_outputs=len(pairs),mean_EPE_px=float(vals.mean()),RMSE_2D_px=float(np.sqrt((vals**2).mean())),median_EPE_px=float(np.median(vals)),scope='post-association, CLEAR IoU>=.5 matched boxes only; excludes FN/FP and is NOT motion-prediction error'))
 gid=collections.Counter(r['GT'] for r in pairs).most_common(1)[0][0];selected=sorted([r for r in pairs if r['GT']==gid],key=lambda r:r['frame']);gg=gt[(gt[:,1]==gid)&(gt[:,0]>p['boundaries'][scene])&(gt[:,6]!=0)&(gt[:,7]==1)];cuts=np.flatnonzero(np.diff(gg[:,0])>1)+1;ff=np.insert(gg[:,0].astype(float),cuts,np.nan);gx=np.insert(gg[:,2]+gg[:,4]/2,cuts,np.nan);gy=np.insert(gg[:,3]+gg[:,5]/2,cuts,np.nan);fig,axes=plt.subplots(1,2,figsize=(12,3.3),layout='constrained')
 for ax,coord,gcoord in zip(axes,['x','y'],[gx,gy]):
  ax.plot(ff,gcoord,color='black',lw=2,label='GT annotated centre');ax.scatter([r['frame'] for r in selected],[r['out_'+coord] for r in selected],s=9,color='#087c70',alpha=.7,label='V82 exported centre (CLEAR-matched)');ax.set(xlabel='Original frame',ylabel=f'Centre {coord} (px)');ax.legend(frameon=False,fontsize=8)
 fig.suptitle(f'{scene}: final output vs GT | GT {gid}, chosen by most matched frames',fontsize=13);fig.savefig(R/f'output_GT_{scene[6:8]}.png',dpi=185);plt.close(fig)
write('output_position_summary.csv',outputstats)
gaps=[]
for gap in [1,2,3,4]:
 rr=[r for r in q if int(r['missing_gap'])==gap]
 for m in models:
  if rr:gaps.append(dict(missing_frames=gap,model=m,queries=len(rr),mean_EPE_WH=float(np.mean([float(r[m+'_EPE_WH']) for r in rr]))))
write('prediction_by_observation_gap.csv',gaps)
