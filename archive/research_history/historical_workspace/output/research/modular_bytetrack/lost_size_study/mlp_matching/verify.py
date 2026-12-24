"""Verify trained weights, split/scaler isolation, checkpoints and metric totals."""
from collections import defaultdict
import json
import numpy as np
import torch
import common as a
from network import PairMLP,fit_scaler,transform
from train import choose_threshold


def main():
    torch.set_num_threads(2);plan=a.verify()
    fits=a.read(a.OUT/'training_summary.csv');assert len(fits)==21
    with np.load(a.OUT/'training_pairs.npz') as f:b,h,ll,y,scenes=[f[k] for k in ['base','history','lengths','labels','scenes']]
    assert len(y)==233 and int(y.sum())==54 and b.shape==(233,16) and h.shape==(233,5,6)
    for q in fits:
        test=q['test_scene'];seed=int(q['seed']);fold=next(v for v in plan['folds'] if v['test']==test)
        checkpoint=a.MODELS/f'{test}_s{seed}.pt';assert a.sha(checkpoint)==q['checkpoint_sha256']
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert saved['fold']==fold
        assert test not in fold['training']+fold['validation'] and not set(fold['training'])&set(fold['validation'])
        train=np.flatnonzero(np.isin(scenes,fold['training']));val=np.flatnonzero(np.isin(scenes,fold['validation']))
        scaler=fit_scaler(b[train],h[train],ll[train]);stored={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
        for k in scaler:assert np.array_equal(scaler[k],stored[k]),(test,seed,k)
        torch.manual_seed(saved['seed']);initial=PairMLP();net=PairMLP();net.load_state_dict(saved['state_dict']);net.eval()
        assert sum(p.numel() for p in net.parameters())==2209
        assert any(not torch.equal(v,saved['state_dict'][k]) for k,v in initial.state_dict().items())
        with torch.inference_mode():scores=torch.sigmoid(net(*transform(b[val],h[val],ll[val],stored))).numpy()
        cutoff,_=choose_threshold(scores,y[val]);assert cutoff==saved['cutoff']==float(q['cutoff'])
    frame=a.read(a.OUT/'frame_audit.csv');metrics=a.read(a.OUT/'metrics.csv');assert len(frame)==21216 and len(metrics)==64
    split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());grouped=defaultdict(list)
    for q in frame:grouped[q['sequence'],q['variant']].append(q)
    for q in metrics:
        if q['sequence']=='COMBINED_SEQ':continue
        ff=grouped[q['sequence'],q['variant']]
        assert [int(r['frame']) for r in ff]==list(range(1,split[q['sequence']]['validation_frames']+1))
        for k in ['FP','FN','IDSW']:assert sum(int(r[k]) for r in ff)==int(q[k])
    for q in a.read(a.OUT/'combined_metrics.csv'):
        rr=[r for r in metrics if r['variant']==q['variant'] and r['sequence']!='COMBINED_SEQ']
        for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert sum(int(r[k]) for r in rr)==int(q[k])
        tp,fp,fn=map(lambda k:float(q[k]),['IDTP','IDFP','IDFN'])
        assert abs(float(q['IDF1'])-100*2*tp/(2*tp+fp+fn))<1e-8
    checks=json.loads((a.OUT/'data_checks.json').read_text());assert all(checks['all7_collection_exports_exact'].values())
    for scene in split:
        assert (a.OUT/'MOT17/trackers/F1_reference/data'/(scene+'.txt')).read_bytes()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
    report=(a.OUT/'report_my.html').read_text();assert report.count('data:image/')==3
    a.save(a.OUT/'verification.json',dict(all21_checkpoint_hashes_and_trained_weights_verified=True,
        all21_scalers_reconstructed_from_train_scenes_only=True,all21_cutoffs_reconstructed_from_inner_validation_only=True,
        all7_reference_exports_exact=True,all21216_frame_audits_verified=True,all64_metric_rows_reconcile=True,
        combined_IDF1_reconstructed=True,portable_figures_embedded=True))
    manifest={str(p.relative_to(a.HERE)):a.sha(p) for p in sorted(a.HERE.rglob('*')) if p.is_file()
              and '__pycache__' not in str(p) and p.name!='manifest.json'}
    a.save(a.OUT/'manifest.json',manifest)
    print('VERIFIED: 21 trained/reloaded networks, train-only scalers, inner-only cutoffs, 7 exact controls, 21216 frames, 64 metric rows.')


if __name__=='__main__':main()
