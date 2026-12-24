import common as c
import json,csv,os
os.environ['MPLCONFIGDIR']=str(c.HERE/'.mplconfig');os.environ['XDG_CACHE_HOME']=str(c.HERE/'.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch,numpy as np
from calibration import load as cal_load
from joint_model import load

def main():
 p=c.prepare();inv=json.loads((c.OUT/'inventory.json').read_text());summaries=[];checks=[];rows=[]
 for e in inv:
  info=next(q for q in p['selection_inputs'] if q['sequence']==e['scene']);z=np.load(e['path']);assert (z['meta'][:,0]>=info['selection_first_frame']).all() and (z['meta'][:,0]<=info['info']['validation_frames']).all();rows.append(dict(sequence=e['scene'],first_frame=info['selection_first_frame'],last_frame=info['info']['validation_frames'],queries=e['stats']['queries'],positive=e['stats']['positive'],no_match=e['stats']['no_match'],mixed=e['stats']['mixed']))
 for mi in p['models']:
  original,_=cal_load(mi['path'])
  for arm in p['arms']:
   folder=c.OUT/'models'/arm/f's{mi["seed"]}';r=json.loads((folder/'summary.json').read_text());summaries.append(r);selected,_=load(folder/'best.pt');equal=all(torch.equal(v,original.state_dict()[k]) for k,v in selected.state_dict().items());checks.append(dict(seed=mi['seed'],arm=arm,all_model_tensors_equal_V52=equal,best_step=r['best_step'],positive_constraint_pass=r['retention_constraint_pass']))
 c.write(c.OUT/'selection_data.csv',rows);c.save(c.OUT/'selection_checks.json',dict(models=checks,selection_frames=1394,selection_queries=sum(e['queries'] for e in rows),verified_no_match=sum(e['no_match'] for e in rows),selection_after_original_training_window=True,training_same_as_V53=True,not_independent_data=True,no09_13_labels_used_for_this_selection=True))
 fig,axes=plt.subplots(1,3,figsize=(12,4))
 for ax,seed in zip(axes,p['seeds']):
  data=list(csv.DictReader((c.OUT/'training'/f's{seed}_steps.csv').open()));ax.plot([int(r['step']) for r in data],[float(r['macro_CE']) for r in data],label='Later-window macro CE');ax.axhline(float(data[0]['macro_CE']),ls='--',color='#b66478',label='Initial checkpoint');ax.set_title(str(seed));ax.set_xlabel('Joint training step');ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(c.OUT/'selection_curves.png',dpi=160);plt.close(fig)
 body='''<h1>Checkpoint Selection with Positive Retention</h1><p>2026-12-11 • More development selection contexts; not an independent dataset test.</p><h2>ဘာပြောင်းသလဲ?</h2><p>V53 joint training တွင်09/13မှ no-match8ခုပါသော static validation ကို သုံးခဲ့သည်။ ယခုမှာ training မထည့်ထားသော နောက်ပိုင်း04/05/11windows ကို selection role အဖြစ် သုံးသည်။ ဒီ windows ကို ယခင်projectတွင် စစ်ပြီးသားဖြစ်၍ independent holdout ဟု မခေါ်ပါ။ လူတူများသည် temporal boundary နှစ်ဖက်လုံးတွင် ရှိနိုင်သည်။</p><p>04:526–1050၊05:419–837၊11:451–900။ Total1394frames၊ queries12,986ခု၊ positives12,911ခု၊ verified no-match75ခု ဖြစ်သည်။ Frozen V52 seed1 policy မှ GT-free decisions ပြီးမှ conservative labels တပ်သည်။ Warm-up first-half frames မှ queryများကို selection ထဲမထည့်ပါ။ Observerနှင့် plain tracker outputs တူသည်။</p>'''
 body+='<table><tr><th>Scene</th><th>Frames</th><th>Queries</th><th>No-match</th></tr>'+''.join('<tr><td>'+r['sequence']+'</td><td>'+str(r['first_frame'])+'–'+str(r['last_frame'])+'</td><td>'+str(r['queries'])+'</td><td>'+str(r['no_match'])+'</td></tr>' for r in rows)+'</table>'
 body+='''<h2>Selection နှစ်မျိုး</h2><ul><li>Unconstrained: later-window macro CE အနည်းဆုံး checkpoint။</li><li>Retention-constrained: positive CE သည် initial checkpoint ထက် မဆိုးသော (numerical tolerance1e-6) checkpoints များအနက် macro CE အနည်းဆုံးကို ရွေးသည်။</li></ul><p>နှစ်မျိုးလုံး same joint training path ၏ steps0,10,...200 ကို သုံးသည်။ Data၊ optimizer၊ minibatches နှင့် training weights path မပြောင်းပါ။ V53 archived selected step တွင် tensor exact တူကြောင်း seed တစ်ခုချင်း စစ်ထားသည်။09/13labelsကို ဒီ selection အတွက် မသုံးပါ။</p><h2>ရလဒ်</h2><p><b>Seeds၃ခုလုံး၊ criteriaနှစ်မျိုးလုံးက step0 V52 checkpoint ကိုပဲ ရွေးသည်။</b> Positive-retention constraint က ရွေးချယ်မှုကို ထပ်မပြောင်းစေပါ။ မူလကတည်းက unconstrained criterion သည် step0 ကို ရွေးထားသောကြောင့် constraint ကြောင့် improvement ရသည်ဟု မဆိုနိုင်ပါ။</p><img src="selection_curves.png" alt="Later-window selection curves"><p>Selected model tensors အားလုံး V52နှင့် exact တူသည်။ ဒါကြောင့် modelအသစ်တိုးတက်ပြီဟု မဆိုပါ။ ဒီပိုကြီးသော development selection set အောက်တွင် V53 joint updates ကို မရွေးသင့်ကြောင်း တွေ့ရခြင်းဖြစ်သည်။</p><h2>ကန့်သတ်ချက်</h2><p>No-match75ခုထဲမှ64ခုသည် scene05 မှဖြစ်၍ scene balance မညီပါ။ Query counts သည် independent people/episodes မဟုတ်ပါ။ Constraint သည် static positive CE ကိုသာ ထိန်းပြီး actual video FN/IDF1 ကို အာမခံမပေးပါ။ Selection data နှင့် selection criterion နှစ်ခုလုံးသည် V53 protocol နှင့် ကွာသဖြင့် ရလဒ်ကို criterion တစ်ခုတည်းကြောင့်ဟု မယူပါ။</p><p>နောက်ဆုံး evaluation ကို images/GT/metricsမစစ်ခင် lockedထားသော public DanceTrack train-partition subset0001/0002/0006 ပေါ်တွင် ပြုလုပ်မည်။ ဒီsubsetကို project training အတွက် မသုံးပါ။ Official hidden test သို့မဟုတ် fullbenchmark မဟုတ်ပါ။</p>'''
 body+='<pre>'+json.dumps(checks,indent=2)+'</pre><p><a href="selection_data.csv">Selection data</a> · <a href="selection_checks.json">Checks</a> · <a href="plan.json">Locked plan</a></p>'
 (c.OUT/'report_my.html').write_text('<!doctype html><html lang="my"><meta charset="utf-8"><title>Retention selection</title><style>body{max-width:1050px;margin:40px auto;padding:0 20px;font:17px/1.9 sans-serif;color:#263247;background:#f7f8fc}table{width:100%;border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ddd}img{width:100%}pre{font-size:12px}</style>'+body+'</html>')
 print('SELECTION REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
