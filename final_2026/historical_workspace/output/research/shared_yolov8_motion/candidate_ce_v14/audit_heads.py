"""Selected-head accuracy by query type; do not tune based on tracking results."""
import ce_config as q
from ce_network import Matcher,categorical_loss,entropy
import torch,json

def main():
    torch.set_num_threads(1);groups=[g for g in json.loads((q.OUT/'groups.json').read_text()) if g['partition']=='validation'];frozen=json.loads((q.OUT/'checkpoints_frozen.json').read_text());models={'untrained':None,**frozen};rows=[];summaries=[]
    for name in models:
        torch.manual_seed(q.SEEDS[0]);m=Matcher()
        if name!='untrained':m.load_state_dict(torch.load(q.OUT/'models'/name/'best.pt',map_location='cpu',weights_only=False)['state_dict'])
        m.eval();selected=[]
        with torch.no_grad():
            for g in groups:
                logits=m(torch.tensor(g['pair']),torch.tensor(g['query']),torch.tensor(g['base']));target=torch.tensor(g['target']);prediction=int(logits.argmax());p=logits.softmax(0)
                category='no_match' if g['no_match'] else 'hard_positive' if g['hard_negative'] else 'easy_positive'
                r=dict(model=name,scene=g['scene'],frame=g['frame'],source_GT=g['source_GT'],category=category,correct=bool(target[prediction]),CE=float(categorical_loss(logits,target)),entropy=float(entropy(logits)),prediction_no_match=prediction==len(logits)-1,true_probability=float(p[target].sum()))
                rows.append(r);selected.append(r)
        for category in ['all','no_match','hard_positive','easy_positive']:
            rr=selected if category=='all' else [r for r in selected if r['category']==category]
            summaries.append(dict(model=name,category=category,queries=len(rr),accuracy=sum(r['correct'] for r in rr)/max(1,len(rr)),CE=sum(r['CE'] for r in rr)/max(1,len(rr)),entropy=sum(r['entropy'] for r in rr)/max(1,len(rr))))
    q.write(q.OUT/'validation_query_audit.csv',rows);q.write(q.OUT/'validation_category_summary.csv',summaries);print('SELECTED HEAD AUDIT COMPLETE')
if __name__=='__main__':main()
