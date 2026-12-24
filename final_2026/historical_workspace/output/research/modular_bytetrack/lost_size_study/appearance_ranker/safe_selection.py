"""Secondary post-hoc validation-constrained selection, retaining all original results."""
import json
from types import SimpleNamespace
import numpy as np
import torch
import common as a
import train as runner
import evaluation
from network import RankMLP,scorer

OUT=a.OUT/'constrained_selection'

def choose(pool):
 prior=next(r for r in pool if r['kind']=='prior')
 feasible=[r for r in pool if float(r['FP'])<=float(prior['FP']) and float(r['Frag'])<=float(prior['Frag']) and float(r['IDSW'])<=float(prior['IDSW']) and float(r['IDF1'])>=float(prior['IDF1'])-1e-9 and float(r['HOTA'])>=float(prior['HOTA'])-1e-9]
 assert feasible
 return max(feasible,key=lambda r:(float(r['IDF1']),float(r['HOTA']),-int(r['IDSW']),{'F1':2,'prior':1,'learned':0}[r['kind']],float(r['bias'])))


def main():
 a.verify();OUT.mkdir(exist_ok=True)
 plan=dict(purpose='Secondary analysis declared after primary MLP results; not a replacement for primary protocol or independent confirmation.',
  constraints='On two INNER scenes only: FP,Frag,IDSW <=matched prior; IDF1,HOTA >=matched prior. Prior always feasible. Select among the SAME six existing candidates; no new biases/weights/training.',
  selection='Among feasible candidates maximize IDF1,HOTA,fewerIDSW,baseline ties,higher bias. No outer score consulted.',source_sha256=a.sha(a.HERE/'safe_selection.py'),primary_plan_sha256=a.sha(a.OUT/'plan.json'))
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==plan
 else:a.save(path,plan)
 torch.set_num_threads(2);sweep=a.read(a.OUT/'inner_validation_sweep.csv');folds=json.loads((a.OUT/'plan.json').read_text())['folds'];split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());root=OUT/'MOT17/trackers';choices=[];inventory=[]
 for fold in folds:
  scene=fold['test']
  for name in ['F1_reference','Appearance_prior080_no_margin']:runner.copy_reference(scene,name,a.OUT/'MOT17/trackers'/name/'data'/(scene+'.txt'),root)
  for seed in a.SEEDS:
   pool=[r for r in sweep if r['test_scene']==scene and int(r['seed'])==seed];best=choose(pool);choices.append(dict(**best,feasible_on_inner_constraints=True))
   name=f'MLP_safe_s{seed}'
   if best['kind']=='learned':
    saved=torch.load(a.MODELS/f'{scene}_s{seed}.pt',map_location='cpu',weights_only=True);net=RankMLP();net.load_state_dict(saved['state_dict']);scale={k:np.array(v,np.float32) for k,v in saved['scaler'].items()};runner.replay(scene,split[scene],name,scorer(net,scale),float(best['bias']),root,inventory=inventory)
   else:runner.copy_reference(scene,name,a.OUT/'MOT17/trackers'/('F1_reference' if best['kind']=='F1' else 'Appearance_prior080_no_margin')/'data'/(scene+'.txt'),root)
 a.write(OUT/'selected_models.csv',choices);a.write(OUT/'replay_inventory.csv',inventory)
 evaluation.a=SimpleNamespace(c=a.c,OUT=OUT,SOURCE=a.SOURCE,STUDY=a.STUDY,sha=a.sha,read=a.read,write=a.write)
 evaluation.evaluate(split,['F1_reference','Appearance_prior080_no_margin']+[f'MLP_safe_s{s}' for s in a.SEEDS]);assert a.sha(a.HERE/'safe_selection.py')==plan['source_sha256']
 a.save(OUT/'checks.json',dict(no_new_model_training=True,same_original_bias_grid=True,inner_constraints_only=True,all21_choices_feasible_on_inner=True,frame_rows=13260,posthoc_secondary_analysis=True,outer_constraints_not_guaranteed=True))


if __name__=='__main__':main()
