"""Verify exported scores, exact selectors, inputs, symmetry, and original hashes."""
import run as r
import numpy as np
import torch,json,csv

def main():
    torch.set_num_threads(4)
    summary=json.loads((r.OUT/'summary.json').read_text())
    n=json.loads((r.OUT/'normalizer.json').read_text());mean=np.array(n['mean'],np.float32);std=np.array(n['std'],np.float32)
    predictions=np.load(r.OUT/'evaluation_scores.npz')
    rows=list(csv.DictReader((r.OUT/'evaluation_pairs.csv').open()));caches={}
    # Reconstruct actual pairs and exchange source/target descriptors.
    a=[];b=[]
    for row in rows[:128]:
        scene=row['scene']
        if scene not in caches:caches[scene]=np.load(r.p.OUT/'source_caches'/f'{scene}.npz')['vectors']
        a.append(caches[scene][int(row['source_index'])]);b.append(caches[scene][int(row['target_index'])])
    a=np.array(a);b=np.array(b);ab=np.c_[np.abs(a-b),a*b];ba=np.c_[np.abs(b-a),b*a]
    z=np.load(r.OUT/'evaluation_pairs.npz')
    assert np.array_equal(ab,ba) and np.array_equal(ab,z['x'][:len(ab)])
    for s in summary['training']:
        path=r.OUT/f"pair_mlp_seed{s['seed']}.pt";assert r.p.digest(path)==s['checkpoint_sha256']
        ck=torch.load(path,map_location='cpu',weights_only=False);m=r.PairMLP().eval();m.load_state_dict(ck['state_dict'])
        assert sum(v.numel() for v in m.parameters())==9313
        assert np.array_equal(r.scores(m,ab,mean,std),r.scores(m,ba,mean,std))
        assert np.array_equal(r.scores(m,z['x'],mean,std),predictions[f"MLP_{s['seed']}"])
    for row in summary['inventory']:
        assert r.p.digest(r.p.OUT/'source_caches'/f"{row['scene']}.npz")==row['cache_sha256']
        assert r.p.digest(r.p.DATA/row['scene']/'gt/gt.txt')==row['gt_sha256']
    assert r.p.digest(r.p.WARM)==json.loads((r.OUT/'plan.json').read_text())['detector_sha256']
    checks=json.loads((r.OUT/'checks.json').read_text());checks.update(dict(actual_reversed_pairs_exact=True,exported_scores_reproduced_all3=True,
        checkpoints_source_caches_GT_detector_hashes_unchanged=True,parameters_9313=True))
    r.save('checks.json',checks)
    print('PASS: actual pair symmetry, all exported model scores, 9313 parameters, source/data/weight integrity.')
if __name__=='__main__':main()
