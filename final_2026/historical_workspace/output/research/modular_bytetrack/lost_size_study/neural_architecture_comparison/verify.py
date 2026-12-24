"""Verify every architecture's actual weights, training isolation and metrics."""
import json,sys,zipfile
from collections import defaultdict,Counter
import numpy as np
import torch
import common as a
from networks import KINDS,create_model,fit_scaler,transform
from train import previous,reference


def main():
    torch.set_num_threads(2);plan=a.verify();fits=a.read(a.OUT/'training_summary.csv')
    assert len(fits)==84 and Counter(q['model'] for q in fits)==Counter({k:21 for k in KINDS})
    with np.load(a.EXPANDED/'results/training_pairs.npz') as f:eb,eh,el,ey,es,states,tids=[f[k] for k in ['base','history','lengths','labels','scenes','source_states','track_ids']]
    with np.load(a.ORIGINAL/'results/training_pairs.npz') as f:ob,oh,ol,oy,os=[f[k] for k in ['base','history','lengths','labels','scenes']]
    expected_params={'mlp':2209,'gru':1697,'lstm':2081,'tcn':1633};identical_inputs={}
    for q in fits:
        kind=q['model'];test=q['test_scene'];seed=int(q['seed']);fold=next(v for v in plan['folds'] if v['test']==test)
        path=a.MODELS/f'{test}_{kind}_s{seed}.pt';assert a.sha(path)==q['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['kind']==kind and saved['fold']==fold
        selected,counts=previous.select_training(es,ey,states,tids,fold['training'],int(q['actual_seed']))
        assert selected.tolist()==saved['expanded_train_indices']
        assert not set(es[selected])&set(fold['validation']+[test])
        scaler=fit_scaler(eb[selected],eh[selected],el[selected])
        stored={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
        for k in scaler:assert np.array_equal(scaler[k],stored[k])
        signature=(selected.tolist(),{k:v.tolist() for k,v in stored.items()})
        key=(test,seed)
        if key in identical_inputs:assert identical_inputs[key]==signature
        else:identical_inputs[key]=signature
        torch.manual_seed(saved['seed']);initial=create_model(kind);net=create_model(kind)
        net.load_state_dict(saved['state_dict']);net.eval()
        assert sum(p.numel() for p in net.parameters())==saved['parameters']==expected_params[kind]
        assert any(not torch.equal(v,saved['state_dict'][k]) for k,v in initial.state_dict().items())
        val=np.flatnonzero(np.isin(os,fold['validation']))
        with torch.inference_mode():scores=torch.sigmoid(net(*transform(ob[val],oh[val],ol[val],stored))).numpy()
        cutoff,_=reference.choose_threshold(scores,oy[val]);assert cutoff==saved['cutoff']==float(q['cutoff'])
        if kind=='mlp':
            old=torch.load(a.EXPANDED/'models'/f'{test}_s{seed}.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(v,old['state_dict'][k]) for k,v in saved['state_dict'].items())
    frames=a.read(a.OUT/'frame_audit.csv');metrics=a.read(a.OUT/'metrics.csv')
    assert len(frames)==68952 and len(metrics)==208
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
        for method in ['F1_reference','IoU_validation_gate']+[f'MLP_s{s}_{mode}' for s in a.SEEDS for mode in ['fixed050','validation']]:
            assert (a.OUT/'MOT17/trackers'/method/'data'/(scene+'.txt')).read_bytes()==(a.EXPANDED/'results/MOT17/trackers'/method/'data'/(scene+'.txt')).read_bytes()
    assert (a.OUT/'report_my.html').read_text().count('data:image/png;base64,')==2
    a.save(a.OUT/'verification.json',dict(all84_trained_weights_and_checkpoint_hashes_verified=True,
        all84_train_only_scalers_and_inner_only_cutoffs_reconstructed=True,all4_architectures_same_fold_seed_samples=True,
        all21_MLP_weight_reproductions_exact=True,all56_controls_and_MLP_exports_exact=True,
        all68952_frame_audits_and208_metric_rows_reconcile=True,combined_IDF1_reconstructed=True,
        architecture_padding_causality_tests=json.loads((a.HERE/'test_checks.json').read_text())))
    a.save(a.OUT/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,device='cpu',torch_threads=2))
    package=a.OUT/'trained_neural_checkpoints.zip'
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.MODELS.glob('*.pt')):z.write(p,'models/'+p.name)
        for n in ['networks.py','network.py','learned_features.py','neural_tracker.py','README.txt']:
            z.write(a.HERE/n,n)
        z.write(a.PROJECT/'kalman.py','kalman.py')
        z.write(a.PROJECT/'assignment.py','assignment.py')
        z.write(a.STUDY/'matching_geometry.py','matching_geometry.py')
        z.write(a.PROJECT/'ambiguity_recovery/ambiguity.py','ambiguity.py')
        for n in ['plan.json','verification.json','environment.json','combined_metrics.csv','architecture_summary.csv']:
            z.write(a.OUT/n,'results/'+n)
    with zipfile.ZipFile(package) as z:assert len([n for n in z.namelist() if n.endswith('.pt')])==84
    manifest={str(p.relative_to(a.HERE)):a.sha(p) for p in sorted(a.HERE.rglob('*')) if p.is_file()
        and '__pycache__' not in str(p) and p.name!='manifest.json'}
    a.save(a.OUT/'manifest.json',manifest)
    print('VERIFIED: 84 actual trained models, 21 identical sample/scaler groups, exact MLP reproduction, 68952 frames, 208 metric rows; 84-checkpoint ZIP created.')


if __name__=='__main__':main()
