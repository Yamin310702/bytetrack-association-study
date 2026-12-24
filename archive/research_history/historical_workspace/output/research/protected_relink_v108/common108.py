from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'expanded_relink_v103'));import common103 as parent
V95=parent.V95;V96=parent.V96;a=parent.a;SEEDS=parent.SEEDS;save=parent.save;write=parent.write;sha=parent.sha;module=parent.module;frames=parent.frames;cache=parent.cache

def freeze():
 if (OUT/'plan.json').exists():return verify()
 base=parent.verify();p={k:base[k] for k in ['scenes','train_end','training_GT_root','selected','excluded','seeds','V95_model_and_bias']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_plan_sha256=sha(parent.OUT/'plan.json'),parent_examples_sha256=sha(parent.OUT/'examples.pkl'),training=dict(epochs=60,lr=.001,wd=.0001,clip=5,seeds=SEEDS,bias_grid=[0,.5,1],bound_per_head=.5,architecture='Frozen original same-seed V95 teacher562 + trainable residual candidate26-16ReLU-1 and query12-8ReLU-1:562new parameters. Each residual .5*tanh; combined advantage correction bounded+-1. Last residual layers initialize zero; baseline bias folded into score. No delay/pending/retry.',loss='Balanced supervised query CE +.25balanced eligible action BCE(hardweight2)+.5positive-vs-negative ranking hinge(margin.5)+1.0teacher-correct-prior protection hinge(min teacher margin,.5) vs no-match and known negative candidates +.05known eligible correction L2. Unknowns masked; structural actions excluded from supervised scoring.',epoch='Mean held-scene new-residual loss;normalize residual only fitting scenes. Same fixed V95 teacher already trained on original prefixes,so NEW-HEAD OOF only;not independent entire-pipeline validation.'),collection='Recollect same full training-only MOT17-04/05/11 natural first-confirmation queries and conservative original V95 labels from exact causal streams. 2787unique frames. No synthetic examples;unknowns not relabeled. No DanceTrack labels in training; V107 external examples motivate category only,not copied into training.',scope='Only score correction at ORIGINAL immediate V95 decision time. Frozen YOLO/OSNet/V82 motion/KF/lifecycle/raw boxes. Exact global one-to-one no-match decoder and alias collision guards. No delayed IDs or retroactive rewriting.',selection='OOF training native fullsequence metrics. Every training scene AND combined FN<=V95,IDSW<=V95,IDF1>=V95,strict combined IDSW reduction. Grid extra margin0/.5/1;choose lowerIDSW,higherIDF1,lowerFN,highermargin ties;elseOFF same-seed V95. Lock before development comparison.',evaluation='Already-audited DanceTrack0023/24/27 only;development comparison,NOT independent. Report all3seeds raw margin0 and locked selection. No0016/0020 images/GT/tuning. No changes after observing comparison.',sources={f.name:sha(f) for f in H.glob('*.py')},teacher_models=base['V95_model_and_bias'])
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return p

def verify():
 parent.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(parent.OUT/'examples.pkl')==p['parent_examples_sha256'];assert not set(p['selected'])&set(p['excluded'])
 for r in p['teacher_models']:assert sha(r['path'])==r['sha256']
 for f,h in p['sources'].items():assert sha(H/f)==h,(f,'source changed')
 return p
if __name__=='__main__':print(json.dumps(freeze(),indent=2))
