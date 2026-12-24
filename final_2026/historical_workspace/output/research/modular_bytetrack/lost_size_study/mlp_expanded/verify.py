"""Reconstruct sampling/scalers/cutoffs and audit all paired tracking results."""
import json
from collections import Counter,defaultdict
import numpy as np
import torch
import common as a
from network import PairMLP,fit_scaler,transform
from train import select_training,reference


def main():
    torch.set_num_threads(2);plan=a.verify()
    with np.load(a.OUT/'training_pairs.npz') as f:
        b,h,ll,y,scenes,states,tids=[f[k] for k in ['base','history','lengths','labels','scenes','source_states','track_ids']]
    with np.load(a.PREVIOUS/'results/training_pairs.npz') as f:ob,oh,ol,oy,os=[f[k] for k in ['base','history','lengths','labels','scenes']]
    assert len(y)==18143 and int(y.sum())==17296 and int((y==0).sum())==847
    lost=np.flatnonzero(states=='lost');assert len(lost)==233
    assert np.array_equal(b[lost],ob) and np.array_equal(h[lost],oh) and np.array_equal(ll[lost],ol) and np.array_equal(y[lost],oy)
    for name in ['neural_tracker.py','learned_features.py','network.py']:assert a.sha(a.HERE/name)==a.sha(a.PREVIOUS/name)
    fits=a.read(a.OUT/'training_summary.csv');assert len(fits)==21
    for q in fits:
        fold=next(f for f in plan['folds'] if f['test']==q['test_scene'])
        path=a.MODELS/f"{q['test_scene']}_s{q['seed']}.pt";assert a.sha(path)==q['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['fold']==fold
        selected,counts=select_training(scenes,y,states,tids,fold['training'],int(q['actual_seed']))
        assert saved['expanded_train_indices']==selected.tolist()
        assert not set(scenes[selected])&set(fold['validation']+[fold['test']])
        for k,v in counts.items():assert int(q[k])==v
        active=selected[(y[selected]==1)&(states[selected]=='tracked')]
        assert all(n<=5 for n in Counter((str(scenes[i]),int(tids[i])) for i in active).values())
        scaler=fit_scaler(b[selected],h[selected],ll[selected]);stored={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
        for k in scaler:assert np.array_equal(scaler[k],stored[k])
        torch.manual_seed(saved['seed']);initial=PairMLP();net=PairMLP();net.load_state_dict(saved['state_dict']);net.eval()
        assert any(not torch.equal(v,saved['state_dict'][k]) for k,v in initial.state_dict().items())
        val=np.flatnonzero(np.isin(os,fold['validation']))
        with torch.inference_mode():scores=torch.sigmoid(net(*transform(ob[val],oh[val],ol[val],stored))).numpy()
        cutoff,_=reference.choose_threshold(scores,oy[val]);assert cutoff==saved['cutoff']==float(q['cutoff'])
    frames=a.read(a.OUT/'frame_audit.csv');metrics=a.read(a.OUT/'metrics.csv')
    assert len(frames)==21216 and len(metrics)==64
    grouped=defaultdict(list)
    for q in frames:grouped[q['sequence'],q['variant']].append(q)
    split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    for q in metrics:
        if q['sequence']=='COMBINED_SEQ':continue
        ff=grouped[q['sequence'],q['variant']]
        assert [int(r['frame']) for r in ff]==list(range(1,split[q['sequence']]['validation_frames']+1))
        for k in ['FP','FN','IDSW']:assert sum(int(r[k]) for r in ff)==int(q[k])
    for q in a.read(a.OUT/'combined_metrics.csv'):
        rr=[r for r in metrics if r['variant']==q['variant'] and r['sequence']!='COMBINED_SEQ']
        for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert sum(int(r[k]) for r in rr)==int(q[k])
        tp,fp,fn=[float(q[k]) for k in ['IDTP','IDFP','IDFN']]
        assert abs(float(q['IDF1'])-100*2*tp/(2*tp+fp+fn))<1e-8
    for scene in split:
        for method in ['F1_reference','IoU_validation_gate']:
            assert (a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt')).read_bytes()==(a.PREVIOUS/'results/MOT17/trackers'/method/'data'/(scene+'.txt')).read_bytes()
    assert all(json.loads((a.OUT/'data_checks.json').read_text())['all7_collection_exports_exact'].values())
    assert (a.OUT/'report_my.html').read_text().count('data:image/png;base64,')==1
    a.save(a.OUT/'verification.json',dict(all18143_labels_and233_original_lost_pairs_verified=True,
        all21_sampling_reconstructed=True,all21_train_only_scalers_and_inner_only_cutoffs_verified=True,
        all21_weight_changes_verified=True,all14_reference_control_exports_exact=True,
        all21216_frame_rows_and64_metrics_reconciled=True,runtime_network_features_byte_identical=True))
    manifest={str(p.relative_to(a.HERE)):a.sha(p) for p in sorted(a.HERE.rglob('*')) if p.is_file()
        and '__pycache__' not in str(p) and p.name!='manifest.json'}
    a.save(a.OUT/'manifest.json',manifest)
    print('VERIFIED: 18143 labels, all233 original lost pairs exact, 21 sampled train-only models, 14 exact controls, 21216 frames.')


if __name__=='__main__':main()
