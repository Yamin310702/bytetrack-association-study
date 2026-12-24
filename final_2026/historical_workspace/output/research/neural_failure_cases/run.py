"""Post-hoc failure audit. GT is diagnostic-only; no training or parameter selection."""
import csv,importlib.util,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import cv2,numpy as np,torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as e
c=e.c;n=e.n
s=importlib.util.spec_from_file_location('failure_training_context',ROOT/'neural_recovery_reid/run.py');r=importlib.util.module_from_spec(s);sys.modules[s.name]=r;s.loader.exec_module(r)
s=importlib.util.spec_from_file_location('failure_metric_context',ROOT/'neural_recovery_study/analyse.py');a=importlib.util.module_from_spec(s);sys.modules[s.name]=a;s.loader.exec_module(a)
ARCH=ROOT/'neural_recovery_augmented/results';METHODS=['reid_archive','augmented'];SEED=20261124

def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
 if rows:c.c.write(p,rows)
 else:p.write_text('')
def dataset(scene,variant,folder,frames):
 cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(folder),TRACKERS_TO_EVAL=[variant],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={scene:frames});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(variant,scene),'pedestrian');return data,metrics

def evaluate(scene,variant,folder,frames):
 data,metrics=dataset(scene,variant,folder,frames);matches={};past=defaultdict(list)
 def observe(f,t,g,iou,sw):matches[f,t]=dict(gid=g,IoU=iou,IDSW=bool(sw));past[t].append((f,g))
 metrics[0].observe_match=observe;clear=metrics[0].eval_sequence(data);hota=metrics[1].eval_sequence(data);identity=a.a.identity_eval(data)
 result=dict(FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*identity['IDF1'],HOTA=100*float(np.mean(hota['HOTA'])))
 return matches,past,result

def load_models(scene):
 old=r.load(ROOT/'neural_recovery_reid/models/seed20261124'/(scene+'_mlp_reid.pt'));new=r.load(ROOT/'neural_recovery_augmented/models/seed20261124'/(scene+'_augmented.pt'));return dict(reid_archive=old,augmented=new)
def replay(scene,info,kind,data,models,collect=False,skip=None):
 model,scale,cut=models[kind];mod,t=e.create(scene,info['fps'],data,kind,model,scale,cut);baseassign=mod.recovery_assign;records=[];rows=[];lookup={};skips=0
 def assign(tracks,dets,pred,min_iou,min_scores):
  nonlocal skips
  pairs,b,h,ll,ov=e.pair_features(tracks,dets,pred,t.frame,info['fps'],'reid');chosen=baseassign(tracks,dets,pred,min_iou,min_scores);selected=set(chosen)
  if collect and pairs:
   scores={}
   for name,(net,sc,ct) in models.items():
    with torch.inference_mode():scores[name]=torch.sigmoid(net(*n.transform(b,h,ll,sc))).numpy().copy()
   for k,(i,j) in enumerate(pairs):
    tr=tracks[i];records.append(dict(scene=scene,variant=kind,frame=t.frame,original_frame=info['first_original_frame']+t.frame-1,track_id=tr.id,det_index=lookup[id(dets[j])],last_seen=tr.last_seen,selected=(i,j) in selected,score=float(scores[kind][k]),cutoff=cut,reference_score_same_state=float(scores['reid_archive'][k]),reference_cutoff=models['reid_archive'][2],augmented_score_same_state=float(scores['augmented'][k]),augmented_cutoff=models['augmented'][2],IoU=float(ov[i,j]),ReID_similarity=float(b[k,-2]),gap=t.frame-tr.last_seen-1,detector_score=dets[j].score,box=dets[j].xyxy.tolist(),pred_box=pred[tr.id].tolist(),source_box=tr.observed_history[-1][1].tolist()))
  if skip:
   removed=[(i,j) for i,j in chosen if (t.frame,tracks[i].id,lookup[id(dets[j])])==skip]
   if removed:
    skips+=len(removed);t.events[:]=[q for q in t.events if not(q['frame']==skip[0] and q['track_id']==skip[1])];chosen=[p for p in chosen if p not in removed]
  return chosen
 mod.recovery_assign=assign;boxes,offsets,_=data
 for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
  dets=[mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[start:end]];lookup={id(d):int(start+k) for k,d in enumerate(dets)}
  obs=t.update(dets);assert len({q.track_id for q in obs})==len(obs) and len({id(q.detection) for q in obs})==len(obs)
  for q in obs:
   left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
 if skip:assert skips==1,(scene,skip,skips)
 return rows,records

def label(records,gt,matches,past,mod):
 perframe={f:gt[gt[:,0]==f] for f in set(q['frame'] for q in records)}
 for q in records:
  tid,frame=q['track_id'],q['frame'];history=[(f,g) for f,g in past[tid] if f<frame][-5:];source=matches.get((q['last_seen'],tid));q['source_GT']=source['gid'] if source else '';q['source_clean']=bool(source and len(history)>=2 and all(g==source['gid'] for _,g in history));q['previous_owner_GT']=history[-1][1] if history else '';q['target_GT']='';q['label']=-1;q['label_reason']='unknown_or_inconsistent_source_owner';current=perframe[frame];valid=(current[:,6]!=0)&(current[:,7]==1);xx=current[:,2:6].copy();np.add(current[:,2],current[:,4],out=xx[:,2]);np.add(current[:,3],current[:,5],out=xx[:,3]);ov=mod.iou_matrix(np.array(q['box'])[None],xx)[0] if len(xx) else np.empty(0);support=np.flatnonzero((ov>=.5)&valid)
  if q['source_clean']:
   if ((ov>=.5)&~valid).any():q['label_reason']='ignored_GT_overlap'
   elif len(support)>1:q['label_reason']='multiple_valid_GT_overlap'
   elif len(support)==1:q['target_GT']=int(current[support[0],1]);q['label']=int(q['target_GT']==q['source_GT']);q['label_reason']='same_GT' if q['label'] else 'different_GT'
   else:q['label']=0;q['label_reason']='no_valid_GT_support'
  hit=matches.get((frame,tid));q['current_CLEAR_GT']=hit['gid'] if hit and q['selected'] else '';q['current_IDSW']=hit['IDSW'] if hit and q['selected'] else False
  q['failure_type']='accepted_wrong_clean_pair' if q['selected'] and q['label']==0 else 'rejected_correct_clean_pair' if not q['selected'] and q['label']==1 else 'accepted_correct_clean_pair' if q['selected'] and q['label']==1 else 'rejected_negative_clean_pair' if q['label']==0 else 'unknown_or_ambiguous'
  q['rejection_reason']='' if q['selected'] else 'score_below_cutoff' if q['score']<q['cutoff'] else 'LAP_conflict_or_cutoff_boundary'

def main():
 cv2.setNumThreads(2);torch.set_num_threads(2);split=json.loads((c.ARCHIVE/'split_info.json').read_text());allrecords=[];checks={};scene_metrics=[];cache={};gts={};modelsets={}
 for scene,info in split.items():
  data=e.load_features(scene);cache[scene]=data;models=load_models(scene);modelsets[scene]=models;gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts[scene]=gt
  for kind in METHODS:
   matches,past,metrics=evaluate(scene,kind,ARCH/'MOT17/trackers',info['validation_frames']);scene_metrics.append(dict(scene=scene,variant=kind,**metrics));rows,records=replay(scene,info,kind,data,models,True);path=OUT/'replay'/kind/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   assert path.read_bytes()==(ARCH/'MOT17/trackers'/kind/'data'/(scene+'.txt')).read_bytes();checks[scene+'/'+kind]=True
   expected=next(v for v in read(ARCH/'metrics.csv') if v['sequence']==scene and v['variant']==kind)
   for key,value in metrics.items():assert abs(value-float(expected[key]))<1e-8
   label(records,gt,matches,past,c.m.original);allrecords.extend(records);print(scene,kind,'instrumentation exact',len(records),'candidates',flush=True)
 # Fixed no-recovery pair dataset isolates scoring differences on identical inputs in every seed.
 disagreements=[];old_audit=[q for q in read(ROOT/'neural_recovery_study/results/pair_label_audit.csv') if int(q['label'])>=0]
 for seed in [20261124,20261125,20261126]:
  root=ARCH if seed==20261124 else ARCH/('seed'+str(seed));pairs=read(root/'outer_pair_predictions.csv');aa=[q for q in pairs if q['model']=='reid_archive'];bb=[q for q in pairs if q['model']=='augmented'];assert len(aa)==len(bb)==len(old_audit)==517
  for orig,aug,meta in zip(aa,bb,old_audit,strict=True):
   assert orig['sequence']==aug['sequence']==meta['sequence'] and orig['label']==aug['label']==meta['label'];o=float(orig['score'])>=float(orig['threshold']);z=float(aug['score'])>=float(aug['threshold']);y=int(orig['label']);outcome='both_correct' if o==z==bool(y) else 'both_wrong' if o==z else 'augmentation_regression' if o==bool(y) else 'augmentation_correction';disagreements.append(dict(seed=seed,scene=orig['sequence'],frame=meta['frame'],track_id=meta['track_id'],source_GT=meta['source_GT'],target_GT=meta['target_GT'],label=y,original_score=orig['score'],original_cutoff=orig['threshold'],augmented_score=aug['score'],augmented_cutoff=aug['threshold'],original_accept=o,augmented_accept=z,outcome=outcome))
 save(OUT/'fixed_pair_disagreements.csv',disagreements)
 candidate_summary=[]
 for kind in METHODS:
  rr=[q for q in allrecords if q['variant']==kind];counts=Counter(q['failure_type'] for q in rr);candidate_summary.append(dict(variant=kind,candidates=len(rr),selected=sum(q['selected'] for q in rr),**counts))
 save(OUT/'candidate_summary.csv',candidate_summary);save(OUT/'scene_metrics.csv',scene_metrics)
 (OUT/'candidate_diagnostics.json').write_text(json.dumps(allrecords,indent=2));save(OUT/'candidate_diagnostics.csv',[{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in q.items()} for q in allrecords])
 # Post-hoc targeted tests, not a deployable GT oracle or a new tracker policy.
 bad=[q for q in allrecords if q['variant']=='augmented' and q['selected'] and q['label_reason']=='different_GT'];bad.sort(key=lambda q:(not q['current_IDSW'],-q['score'],q['scene'],q['frame']));selected=[]
 for q in bad:
  if len(selected)==4:break
  if any(q['scene']==v['scene'] and abs(q['frame']-v['frame'])<15 for v in selected):continue
  selected.append(q)
 causal=[]
 for i,q in enumerate(selected,1):
  scene=q['scene'];info=split[scene];rows,_=replay(scene,info,'augmented',cache[scene],modelsets[scene],skip=(q['frame'],q['track_id'],q['det_index']));root=OUT/'counterfactuals'/f'case{i:02d}'/'trackers';path=root/'skip_one/data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
  baseline=np.loadtxt(ARCH/'MOT17/trackers/augmented/data'/(scene+'.txt'),delimiter=',',ndmin=2);changed=np.asarray(rows);assert np.array_equal(baseline[baseline[:,0]<q['frame']],changed[changed[:,0]<q['frame']]);_,_,after=evaluate(scene,'skip_one',root,info['validation_frames']);before=next(v for v in scene_metrics if v['scene']==scene and v['variant']=='augmented');causal.append(dict(case_id=f'case{i:02d}',scene=scene,frame=q['frame'],original_frame=q['original_frame'],track_id=q['track_id'],source_GT=q['source_GT'],target_GT=q['target_GT'],score=q['score'],cutoff=q['cutoff'],IoU=q['IoU'],ReID_similarity=q['ReID_similarity'],gap=q['gap'],**{'before_'+k:before[k] for k in after},**{'skip_'+k:after[k] for k in after},**{'delta_'+k:after[k]-before[k] for k in after}));q['case_id']=f'case{i:02d}';print('Skip-one test',causal[-1],flush=True)
 save(OUT/'skip_one_counterfactuals.csv',causal)
 # Two rejected positive examples, prefer a different decision by the old scorer on the SAME state.
 rejected=[q for q in allrecords if q['variant']=='augmented' and not q['selected'] and q['label']==1];rejected.sort(key=lambda q:(not(q['reference_score_same_state']>=q['reference_cutoff']),q['score']-q['cutoff']))
 for q in rejected:
  if len(selected)>=6:break
  if any(q['scene']==v['scene'] and abs(q['frame']-v['frame'])<10 for v in selected):continue
  q['case_id']=f'case{len(selected)+1:02d}';selected.append(q)
 (OUT/'illustrated_cases.json').write_text(json.dumps(selected,indent=2));illustrate(selected,gts,split)
 relink=read(ARCH/'relink_events.csv');original={(q['sequence'],q['gt_id'],q['start_frame'],q['end_frame']):q for q in relink if q['variant']=='reid_archive'};transitions=[]
 for q in relink:
  if q['variant']=='augmented':
   old=original[q['sequence'],q['gt_id'],q['start_frame'],q['end_frame']];transitions.append(dict(scene=q['sequence'],gt_id=q['gt_id'],start_frame=q['start_frame'],end_frame=q['end_frame'],gap=q['gap'],original_outcome=old['outcome'],augmented_outcome=q['outcome'],original_anchor=old['anchor_ID'],original_post=old['first_post_ID'],augmented_anchor=q['anchor_ID'],augmented_post=q['first_post_ID']))
 save(OUT/'relink_transitions.csv',transitions);report(candidate_summary,disagreements,causal,selected,transitions)
 c.m.study.save_json(OUT/'checks.json',dict(all14_instrumented_replays_exact=checks,original_pair517_inputs_aligned_all3seeds=True,GT_only_posthoc_diagnostics=True,single_update_intervention_only=True,all_intervention_prefixes_identical=True,all14_metrics_equal_archive=True,diagnostic_only_not_new_validated_policy=True,cases_illustrated=len(selected)));c.m.verify_frozen_sources()

def illustrate(cases,gts,split):
 from PIL import Image,ImageDraw,ImageFont
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
 for q in cases:
  scene=q['scene'];info=split[scene];export=np.loadtxt(ARCH/'MOT17/trackers/augmented/data'/(scene+'.txt'),delimiter=',',ndmin=2);frames=list(dict.fromkeys([q['last_seen'],q['frame'],min(info['validation_frames'],q['frame']+1),min(info['validation_frames'],q['frame']+10)]));gt=gts[scene];ids={int(q['source_GT'])}
  if q['target_GT']!='':ids.add(int(q['target_GT']))
  relevant=gt[(np.isin(gt[:,1],list(ids)))&(gt[:,0]>=frames[0])&(gt[:,0]<=frames[-1])];bounds=np.array([q['box'],q['pred_box'],q['source_box']]+[[g[2],g[3],g[2]+g[4],g[3]+g[5]] for g in relevant]);left=max(0,int(bounds[:,0].min()-100));top=max(0,int(bounds[:,1].min()-90));right=min(info['width'],int(bounds[:,2].max()+100));bottom=min(info['height'],int(bounds[:,3].max()+90));panels=[]
  for frame in frames:
   original=info['first_original_frame']+frame-1;path=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';im=cv2.imread(str(path));assert im is not None
   def box(b,color,text):
    x1,y1,x2,y2=map(int,b);cv2.rectangle(im,(x1,y1),(x2,y2),color,3);cv2.putText(im,text,(x1,max(22,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
   for g in gt[(gt[:,0]==frame)&np.isin(gt[:,1],list(ids))]:box([g[2],g[3],g[2]+g[4],g[3]+g[5]],(60,220,60) if int(g[1])==int(q['source_GT']) else (20,180,255),'GT'+str(int(g[1])))
   if frame==q['frame']:box(q['pred_box'],(255,210,20),'pred T'+str(q['track_id']));box(q['box'],(180,40,240),'candidate')
   crop=im[top:bottom,left:right];scale=min(650/max(1,crop.shape[1]),470/max(1,crop.shape[0]));crop=cv2.resize(crop,None,fx=scale,fy=scale);panel=Image.new('RGB',(680,530),'#edf3f7');pic=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));panel.paste(pic,((680-pic.width)//2,50));draw=ImageDraw.Draw(panel);draw.text((15,10),f'Local {frame} / original {original} | T{q["track_id"]} output: '+('yes' if np.any((export[:,0]==frame)&(export[:,1]==q['track_id'])) else 'no'),font=font,fill='#173047');panels.append(panel)
  canvas=Image.new('RGB',(1360,1200),'white');draw=ImageDraw.Draw(canvas);draw.text((20,10),f"{q['case_id']} | {scene} | T{q['track_id']} | {q['failure_type']}",font=font,fill='#173047');draw.text((20,42),f"Source GT{q['source_GT']} -> candidate GT{q['target_GT']} | score {q['score']:.3f} / cutoff {q['cutoff']:.2f}",font=font,fill='#173047');draw.text((20,74),f"IoU {q['IoU']:.3f} | ReID {q['ReID_similarity']:.3f} | gap {q['gap']} | green=source GT, orange=other GT",font=font,fill='#173047')
  for i,panel in enumerate(panels):canvas.paste(panel,((i%2)*680,120+(i//2)*530))
  canvas.save(OUT/(q['case_id']+'.png'))

def report(summary,disagreements,causal,cases,transitions):
 text=['FAILURE CASE AUDIT — POST-HOC, PRIMARY SEED','', 'Same clean seven-scene test, frozen original ReID MLP versus synthetic-augmented MLP. No new training or tuning. All14 instrumented trajectory exports reproduce archived bytes.', '', 'CANDIDATE-LEVEL DIAGNOSTICS (each method has its own trajectory; counts are NOT paired differences)']
 text.extend(str(q) for q in summary)
 text+=['Unknown/ambiguous labels are excluded from clean-error counts. Accepted wrong clean pair means candidate has a different unique valid GT or lacks valid GT support; it is not automatically a CLEAR FP or IDSW. Rejected correct pairs may be below score cutoff or lose a LAP conflict. These are different populations from the fixed517 classification pairs.', '', 'FIXED517 IDENTICAL-INPUT PAIR DISAGREEMENTS, ALL SEEDS']
 for seed in [20261124,20261125,20261126]:text.append(str(seed)+': '+str(dict(Counter(q['outcome'] for q in disagreements if q['seed']==seed))))
 text+=['','IMPORTANT: BETTER LOCAL CLASSIFICATION DID NOT MEAN BETTER TRACKING', 'On the fixed517 pairs, augmented accuracy improves61.12->66.15%,45.84->64.22%,60.54->68.47% across the three seeds (see previous training report). However closed-loop IDF1/HOTA regress in all seeds. Fixed pair examples come from no-recovery teacher states; real decisions change later states/candidate availability, and one wrong identity update can have unequal long-term cost. This documents the local-versus-sequence gap, not a proven single universal cause.', 'Primary actual selected-recovery CLEAR outcomes: original45 CLEAR_FP/5 cross-GT-owner changes versus augmented107 CLEAR_FP/24 cross-GT-owner changes. These use each model own trajectory, can include uncertain/unclean sources, and differ from the conservative unique-GT pair counts above.','', 'SAME233 LOW-VISIBILITY COHORT TRANSITIONS: ORIGINAL -> AUGMENTED'];text.append(str(dict(Counter((q['original_outcome'],q['augmented_outcome']) for q in transitions))))
 text+=['','TARGETED SINGLE-UPDATE SKIP TESTS','Select up to4 high-score wrong-GT accepted events post-hoc, prioritizing immediate CLEAR IDSW and separated frames. Skip only that recovery association; detections/model/cutoffs/all later code unchanged. Export prefix before event identical. Evaluate the entire scene after intervention. This establishes a local intervention effect conditional on this run; it is not an online GT-free rule or unbiased method benchmark. Skipping can improve some metrics and worsen others; subsequent LAP is not rerun at the skipped frame.']
 for q in causal:text.append(str(q))
 text+=['','ILLUSTRATED CASES','GT IDs are dataset identities; tracker IDs are local to their own run. Different numerical track IDs across methods do not themselves imply error. Green GT is earlier source identity, orange GT another identity, cyan predicted track, magenta candidate detector box. Predictions/detections drawn only at decision frame. Images are raw video crops, not generated images.']
 for q in cases:text.append(f"{q['case_id']}: {q['scene']} localframe{q['frame']} original{q['original_frame']}, T{q['track_id']}, GT{q['source_GT']} -> GT{q['target_GT']}, {q['failure_type']}, {q['rejection_reason']}, score{q['score']:.4f}/cutoff{q['cutoff']}, IoU{q['IoU']:.4f}, ReID{q['ReID_similarity']:.4f}")
 text+=['','မြန်မာလို ရှင်းလင်းချက်','Failureကို သုံးပိုင်းခွဲစစ်ထားပါတယ်။ မချိတ်သင့်တာကိုလက်ခံခြင်း၊ ချိတ်သင့်တာကိုပယ်ခြင်း၊ ကွယ်ပြီး IDအဟောင်းပြန်မရခြင်း ဖြစ်ပါတယ်။ GTကို diagnostic labelနဲ့ offline evaluationအတွက်သာ သုံးပါတယ်။','မှားသော updateတစ်ခုကိုသာဖြုတ်ပြီး sceneအပြည့်ပြန်runသည့် testက အဲဒီ updateရဲ့ localသက်ရောက်မှုကို ပြပါတယ်။ Testမှာ GTသိပြီးမှ ရွေးထားတာဖြစ်လို့ deployလုပ်နိုင်သောနည်းအသစ် သို့မဟုတ် general improvementဟု မခေါ်ပါ။','MLPscoreမြင့်ခြင်းနဲ့ ReIDsimilarityမြင့်ခြင်းက လူတူကြောင်းအာမခံမပေးပါ။ Detection boxကလူနှစ်ဦးလုံးပါခြင်း၊ predictedmotionနဲ့ အနီးဆုံးအခြားလူကိုတွေ့ခြင်း၊ templateမှားခြင်းစသည့်ရှင်းပြချက်များကို ပုံနှင့်အတူ စစ်ဆေးရပါမယ်။ ပုံတစ်ပုံကြည့်ရုံနဲ့ အကြောင်းရင်းအတိအကျမဆုံးဖြတ်ပါ။']
 (OUT/'report.txt').write_text('\n'.join(text)+'\n')
 import html
 body='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MLP failure case audit</title><style>body{background:#eef3f7;color:#173047;font-family:Arial,"Myanmar Sangam MN",sans-serif;line-height:1.9}main{max-width:1250px;margin:25px auto;background:white;padding:30px;border-radius:18px}h1,h2{color:#137e78}img{width:100%;border:1px solid #dbe4ec;margin:12px 0}.card{padding:18px;background:#f3f7fa;margin:18px 0;border-radius:12px}pre{white-space:pre-wrap;font-size:13px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:left}.scroll{overflow:auto}a{color:#087e83}</style><main><h1>MLP Failure Cases — ဘယ်နေရာမှာ မှားသလဲ?</h1><p>မူလ ReID MLP နဲ့ augmented MLPကို တူညီသော detection/videoတွေနဲ့ စစ်ထားပါတယ်။ ဒီ auditက diagnosisဖြစ်ပြီး modelအသစ် trainလုပ်ခြင်း၊ test labelsနဲ့ thresholdညှိခြင်း မပါပါ။</p><h2>Actual recovery candidates</h2><div class="scroll"><table><tr><th>Model</th><th>Candidates</th><th>Selected</th><th>Accepted wrong clean pair</th><th>Rejected correct clean pair</th></tr>'''
 for q in summary:body+='<tr>'+''.join('<td>'+str(q.get(k,0))+'</td>' for k in ['variant','candidates','selected','accepted_wrong_clean_pair','rejected_correct_clean_pair'])+'</tr>'
 body+='</table></div><p>Modelတစ်ခုစီ၏ trajectoryက ကွာသွားနိုင်လို့ အထက်က pair countsတွေဟာ identical-input comparison မဟုတ်ပါ။ Unknown/ambiguous labelsများကို clean error countမှာ မထည့်ပါ။</p><h2>တူညီသော 517 pairsပေါ်က decision ကွာခြားချက်</h2><div class="scroll"><table><tr><th>Seed</th><th>မူလမှန် → အသစ်မှား</th><th>မူလမှား → အသစ်မှန်</th><th>နှစ်ခုလုံးမှန်</th><th>နှစ်ခုလုံးမှား</th></tr>'
 for seed in [20261124,20261125,20261126]:
  co=Counter(q['outcome'] for q in disagreements if q['seed']==seed);body+='<tr>'+''.join('<td>'+str(v)+'</td>' for v in [seed,co['augmentation_regression'],co['augmentation_correction'],co['both_correct'],co['both_wrong']])+'</tr>'
 body+='</table></div><p><b>အရေးကြီးသောတွေ့ရှိချက်:</b> တူညီသော517pairsပေါ်မှာ augmented MLP၏ accuracyက seedသုံးခုလုံးမှာတိုးပါတယ်။ သို့သော် videoထဲ ပြန်runသော IDF1/HOTAကသုံးခုလုံးကျပါတယ်။ Pairတစ်တွဲချင်းမှန်ခြင်းနဲ့ အချိန်ကြာကြာ IDဆက်ထိန်းနိုင်ခြင်း မတူပါ။ Actual recoveryမှာ CLEAR false-positive selectionsက45→107၊ ယခင် GTownerနဲ့ မတူသောသူကိုချိတ်မှုက5→24ဖြစ်ပါတယ်။ ဒါတွေက modelတစ်ခုစီရဲ့ trajectoryပေါ်က countsဖြစ်ပြီး အထက်က conservative clean-pair countsနဲ့ မတူပါ။</p><h2>မှားချိတ်သော updateတစ်ခုကိုသာ ဖြုတ်ကြည့်ခြင်း</h2><p>တူညီသော sceneကို ပြန်runပြီး ရွေးထားသော recoveryတစ်ခုကိုသာ ပယ်ထားပါတယ်။ ပထမကွဲသည့်အချိန်မတိုင်မီ outputအတိအကျတူပါတယ်။ ဒီ testက GTသိပြီးရွေးသော post-hoc interventionဖြစ်လို့ deployလုပ်နိုင်သောနည်းအသစ်ဟု မယူဆရပါ။</p><div class="scroll"><table><tr><th>Case / GT source→target</th><th>ΔIDSW</th><th>ΔFN</th><th>ΔFrag</th><th>ΔIDF1</th><th>ΔHOTA</th></tr>'
 for q in causal:body+='<tr><td>'+f"{q['case_id']} / GT{q['source_GT']}→GT{q['target_GT']}"+'</td>'+''.join('<td>'+f"{q['delta_'+k]:+.4f}"+'</td>' for k in ['IDSW','FN','Frag','IDF1','HOTA'])+'</tr>'
 body+='</table></div><p>Δသည် skip-one minus original augmented run ဖြစ်ပါတယ်။ IDSW/FN/Fragမှာ negativeကကောင်း၊ IDF1/HOTAမှာ positiveကကောင်းပါတယ်။ Metricတစ်ခုကောင်းပြီးတစ်ခုဆိုးနိုင်ပါတယ်။</p><h2>Frame evidence</h2><p>အစိမ်း=အရင် trackရဲ့ GTလူ၊ လိမ္မော်=အခြား GTလူ၊ cyan=predicted track box၊ magenta=candidate box။ TrackIDနံပါတ်က modelအလိုက်မတူနိုင်ပါ။ GT IDsနဲ့ identity continuityကို ဆုံးဖြတ်ပါတယ်။</p>'
 for q in cases:body+=f"<div class='card'><b>{q['case_id']}: {q['scene']}, original frame {q['original_frame']}</b><br>Track T{q['track_id']} / GT{q['source_GT']} → GT{q['target_GT']}<br>{q['failure_type']} — {q['rejection_reason']}<br>MLP {q['score']:.3f} / cutoff {q['cutoff']:.2f}; IoU {q['IoU']:.3f}; ReID {q['ReID_similarity']:.3f}<img src='{q['case_id']}.png' alt='Failure case frame evidence'></div>"
 body+='<h2>Full evidence</h2><p><a href="report.txt">Report</a> · <a href="candidate_diagnostics.csv">All candidate details</a> · <a href="fixed_pair_disagreements.csv">All-seed paired decisions</a> · <a href="skip_one_counterfactuals.csv">Skip-one tests</a> · <a href="relink_transitions.csv">Recovery transitions</a> · <a href="checks.json">Checks</a></p><pre>'+html.escape('\n'.join(text))+'</pre></main></html>'
 (OUT/'report_my.html').write_text(body)
if __name__=='__main__':main()
