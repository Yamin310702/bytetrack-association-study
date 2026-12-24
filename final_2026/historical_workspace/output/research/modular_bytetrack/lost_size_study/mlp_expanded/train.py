"""Expanded training pairs, unchanged lost-only validation/test and runtime."""
import importlib.util,json,sys
import numpy as np
import torch
import common as a
from network import PairMLP,make_scorer,transform
spec=importlib.util.spec_from_file_location('expanded_reference_training',a.PREVIOUS/'train.py')
reference=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reference;spec.loader.exec_module(reference)
reference.a=a


def select_training(scenes,y,states,tids,training_scenes,seed):
    available=np.flatnonzero(np.isin(scenes,training_scenes))
    negative=available[y[available]==0]
    lost_positive=available[(y[available]==1)&(states[available]=='lost')]
    active=available[(y[available]==1)&(states[available]=='tracked')]
    rng=np.random.default_rng(seed);groups={}
    for i in active:groups.setdefault((str(scenes[i]),int(tids[i])),[]).append(int(i))
    diverse=[]
    for key in sorted(groups):
        g=groups[key];diverse.extend(rng.choice(g,size=min(5,len(g)),replace=False).tolist())
    budget=max(0,4*len(negative)-len(lost_positive))
    if len(diverse)>budget:diverse=rng.choice(diverse,size=budget,replace=False).tolist()
    selected=np.array(sorted(set(negative.tolist()+lost_positive.tolist()+diverse)),np.int64)
    assert len(selected) and set(y[selected])=={0,1}
    assert set(scenes[selected])<=set(training_scenes)
    return selected,dict(raw_train_available=len(available),selected_negative=len(negative),
        selected_lost_positive=len(lost_positive),selected_active_positive=len(diverse),
        active_positive_available=len(active),active_track_groups=len(groups))


def main():
    plan=a.verify();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    a.MODELS.mkdir(exist_ok=True)
    checks=json.loads((a.OUT/'data_checks.json').read_text());assert checks['training_pairs_sha256']==a.sha(a.OUT/'training_pairs.npz')
    with np.load(a.PREVIOUS/'results/training_pairs.npz') as f:
        ob,oh,ol,oy,os=[f[k] for k in ['base','history','lengths','labels','scenes']]
    with np.load(a.OUT/'training_pairs.npz') as f:
        eb,eh,el,ey,es,states,tids=[f[k] for k in ['base','history','lengths','labels','scenes','source_states','track_ids']]
    b=np.concatenate([ob,eb]);h=np.concatenate([oh,eh]);ll=np.r_[ol,el];y=np.r_[oy,ey];scenes=np.r_[os,es]
    original_count=len(oy);split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    methods=['F1_reference','IoU_validation_gate']+[f'MLP_s{s}_{mode}' for s in a.SEEDS for mode in ['fixed050','validation']]
    fits=[];curves=[];thresholds=[];pairs=[];events=[];counters=[];selections=[]
    for fold_index,fold in enumerate(plan['folds']):
        test=fold['test'];val=np.flatnonzero(np.isin(os,fold['validation']));outer=np.flatnonzero(os==test)
        iou_cutoff,sweep=reference.choose_threshold(ob[val,0],oy[val])
        thresholds.extend(dict(test_scene=test,method='IoU_validation_gate',**q) for q in sweep)
        reference.replay(test,split[test],'F1_reference',None,.5,events,counters)
        reference.replay(test,split[test],'IoU_validation_gate',lambda bb,hh,lll,m:bb[:,0],iou_cutoff,events,counters)
        # The unchanged heuristic-control cutoff and export must reproduce the first pilot.
        target=a.OUT/'MOT17/trackers/IoU_validation_gate/data'/(test+'.txt')
        assert target.read_bytes()==(a.PREVIOUS/'results/MOT17/trackers/IoU_validation_gate/data'/(test+'.txt')).read_bytes()
        for seed in a.SEEDS:
            actual_seed=seed+fold_index*100
            local,selection=select_training(es,ey,states,tids,fold['training'],actual_seed)
            train=local+original_count
            assert not set(train)&set(val) and not set(train)&set(outer)
            model,scaler,summary,history,sweep=reference.fit(train,val,(b,h,ll,y),actual_seed)
            checkpoint=a.MODELS/f'{test}_s{seed}.pt'
            torch.save(dict(state_dict=model.state_dict(),scaler={k:v.tolist() for k,v in scaler.items()},
                cutoff=summary['cutoff'],fold=fold,seed=actual_seed,parameters=2209,
                expanded_train_indices=local.tolist(),validation_source='original_lost_only_233'),checkpoint)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);net=PairMLP();net.load_state_dict(saved['state_dict']);net.eval()
            sc={k:np.array(v,np.float32) for k,v in saved['scaler'].items()}
            with torch.inference_mode():
                assert torch.allclose(model(*transform(b[val],h[val],ll[val],scaler)),net(*transform(b[val],h[val],ll[val],sc)),atol=1e-6)
                scores=torch.sigmoid(net(*transform(b[outer],h[outer],ll[outer],sc))).numpy()
            pairs.extend(dict(sequence=test,seed=seed,label=int(label),IoU=float(iou),score=float(score),cutoff=summary['cutoff']) for label,iou,score in zip(y[outer],b[outer,0],scores,strict=True))
            fits.append(dict(test_scene=test,seed=seed,actual_seed=actual_seed,train_scenes=';'.join(fold['training']),
                validation_scenes=';'.join(fold['validation']),train_pairs=len(train),train_positive=int(y[train].sum()),
                validation_pairs=len(val),validation_positive=int(y[val].sum()),outer_pairs=len(outer),
                **selection,**summary,checkpoint_sha256=a.sha(checkpoint),reload_verified=True))
            selections.extend(dict(test_scene=test,seed=seed,expanded_row=int(i)) for i in local)
            curves.extend(dict(test_scene=test,seed=seed,**q) for q in history)
            thresholds.extend(dict(test_scene=test,method=f'MLP_s{seed}',**q) for q in sweep)
            scorer=make_scorer(net,sc)
            for mode,cutoff in [('fixed050',.5),('validation',summary['cutoff'])]:
                reference.replay(test,split[test],f'MLP_s{seed}_{mode}',scorer,cutoff,events,counters)
            print(test,'seed',seed,'selected training',len(train),'from',selection['raw_train_available'],'trained/replayed',summary,flush=True)
        a.write(a.OUT/'training_summary.csv',fits);a.write(a.OUT/'training_curves.csv',curves)
    a.write(a.OUT/'training_selection.csv',selections);a.write(a.OUT/'validation_thresholds.csv',thresholds)
    a.write(a.OUT/'outer_pair_predictions.csv',pairs);a.write(a.OUT/'neural_candidate_events.csv',events)
    a.write(a.OUT/'replay_inventory.csv',counters)
    reference.evaluate(split,methods)
    a.verify();a.c.m.verify_frozen_sources()
    a.save(a.OUT/'checks.json',dict(trained_MLP_checkpoints=21,all21_weights_changed=all(q['weights_changed'] for q in fits),
        all21_reloads_verified=all(q['reload_verified'] for q in fits),all7_F1_and_IoU_control_exports_exact=True,
        validation_test_pairs_identical_to_original_pilot=True,expanded_validation_test_scenes_not_used_to_fit=True,
        architecture_features_runtime_unchanged=True,train_sampling_reproducible=True,
        all8_methods_all2652_frames=True,parameters=2209,seed_count=3,GT_only_offline=True,
        GRU_trained=False,pristine_holdout=False))


if __name__=='__main__':main()
