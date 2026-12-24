import config as s
import json

def main():
 entries=[]
 for seed in s.SEEDS:
  p=s.OUT/'models'/f's{seed}'/'best.pt';r=json.loads(p.with_name('summary.json').read_text());assert s.digest(p)==r['checkpoint_sha256'];entries.append(dict(seed=seed,path=str(p),sha256=s.digest(p),best_epoch=r['best_epoch'],selected_weights_changed=r['selected_weights_changed']))
 p=s.OUT/'models_frozen.json'
 if p.exists():assert json.loads(p.read_text())==entries
 else:s.save(p,entries)
 print('ALL3 ASSOCIATION MODELS FROZEN',entries)
if __name__=='__main__':main()
