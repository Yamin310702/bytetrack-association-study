"""Reconstruct exactly which expanded records reached each chosen checkpoint."""
import config_early as c
import json,numpy as np
from train_early import exposure

def seen_indices(arm,seed,rounds,n):
    if arm=='small_ES':return list(range(99))*rounds
    rng=np.random.default_rng(seed);rotation=[];cursor=0;seen=[]
    for _ in range(rounds):
        sample=[]
        while len(sample)<99:
            if cursor>=len(rotation):rotation=rng.permutation(n).tolist();cursor=0
            k=min(99-len(sample),len(rotation)-cursor);sample.extend(rotation[cursor:cursor+k]);cursor+=k
        seen.extend(sample)
    return seen

def main():
    data=json.loads((c.OUT/'data_inventory.json').read_text());allrows=data['records'];out=[]
    for arm in c.ARMS:
        pool=[r for r in allrows if r['partition']=='train' and (arm=='expanded_ES' or r['origin']=='original')]
        for seed in c.SEEDS:
            s=json.loads((c.folder(arm,seed)/'summary.json').read_text())
            for which,rounds in [('selected',s['best_round']),('final',s['rounds_run'])]:
                seen=seen_indices(arm,seed,rounds,len(pool));e=exposure(pool,seen)
                expected=s['best_exposure'] if which=='selected' else {k:v for k,v in s['final_exposure'].items() if k!='round'}
                assert e==expected
                records=[pool[i] for i in sorted(set(seen))]
                out.append(dict(arm=arm,seed=seed,checkpoint=which,rounds=rounds,**e,
                    additional_images=sum(r['origin']!='original' for r in records),low_visibility_images=sum(r.get('low_visibility',False) for r in records),
                    visibility_dip_images=sum(r.get('visibility_dip',False) for r in records)))
    c.write(c.OUT/'exposure_audit.csv',out)
    c.save(c.OUT/'exposure_checks.json',dict(selected_and_final_sampling_exactly_reconstructed=True,pool_size_not_confused_with_actual_exposure=True))
    print('PASS: all selected/final data exposure reconstructed from independent sampler.')
if __name__=='__main__':main()
