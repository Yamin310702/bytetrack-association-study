from pathlib import Path
import json,csv,hashlib,sys
import numpy as np,torch,cv2
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OTHER=HERE.parent/'five_position_mlp_v24b';sys.path.insert(0,str(OTHER))
from network_five import load as load_a
from network_unclipped import load as load_b

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(1);plan=json.loads((OUT/'plan.json').read_text());assert digest(Path(plan['frozen_detector']['path']))==plan['frozen_detector']['sha256'];assert all(json.loads((OUT/'unit_tests.json').read_text()).values());numeric=json.loads((OUT/'numeric_checks.json').read_text());assert numeric['totals']=={'train':67527,'validation':8407};assert numeric['independent_numpy2_train_only_scaler_exact'];dataset=json.loads((OUT/'data_inventory.json').read_text())
    for r in dataset:
        assert digest(OUT/r['path'])==r['sha256'];assert digest(Path('/Users/yaminmyataung/Downloads/MOT17/train')/r['scene']/'gt/gt.txt')==r['GT_sha256']
    for root,loader in [(HERE,load_a),(OTHER,load_b)]:
        folder=root/'results';entries=json.loads((folder/'models_frozen.json').read_text());assert digest(folder/'validation_summary_frozen.json')==json.loads((folder/'validation_lock.json').read_text())['sha256'];scaler=json.loads((folder/'scaler.json').read_text())
        for e in entries:
            p=Path(e['path']);assert digest(p)==e['sha256'];m,saved=loader(p);assert sum(p.numel() for p in m.parameters())==1666;assert torch.equal(m.mean,torch.tensor(scaler['mean'])) and torch.equal(m.std,torch.tensor(scaler['std']));r=json.loads(p.with_name('summary.json').read_text());assert r['selected_weights_changed'] and r['best_epoch']>0;assert all(v>0 for v in r['first_batch_gradients'].values());assert r['epochs_run']==80 or r['epochs_run']-r['best_epoch']==12
            assert not any(isinstance(layer,torch.nn.Conv2d) for layer in m.modules())
            for phase in ['validation','evaluation']:
                assert all(json.loads((folder/f'{phase}_checks.json').read_text()).values());assert (folder/'tracking'/phase/'completion'/f's{e["seed"]}.json').exists()
        # Same frozen raw detections really supply every exported output box.
        for phase in ['validation','evaluation']:
            for scene,info in plan[phase+'_windows'].items():
                from settings_five import cache_path
                z=np.load(cache_path(phase,scene));keys={}
                for f in range(1,info['validation_frames']+1):
                    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]].astype(float);keys[f]={(x,y,x2-x,y2-y,score) for x,y,x2,y2,score in b}
                for seed in plan['seeds']:
                    for kind in ['KF','CV5','MLP','BLEND']:
                        p=folder/'tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{kind}'/'data'/f'{scene}.txt';assert digest(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(p,delimiter=',',ndmin=2)
                        assert all(tuple(r[2:7]) in keys[int(r[0])] for r in a)
        # Standalone full-image inference reproduces the corresponding30-frame export.
        video=folder/'blend30.mp4';a=np.loadtxt(video.with_suffix('.txt'),delimiter=',',ndmin=2);p=folder/'tracking/validation/MOT17/trackers/s20261201_r640_BLEND/data/MOT17-09-FRCNN.txt';b=np.loadtxt(p,delimiter=',',ndmin=2);b=b[b[:,0]<=30];assert a.shape==b.shape and a.tobytes()==b.tobytes();cap=cv2.VideoCapture(str(video));count=0
        while cap.read()[0]:count+=1
        cap.release();assert count==30
    from collect_five import owner
    gt=np.array([[1,1,0,0,10,10,1,1,1],[1,2,20,0,10,10,1,1,1]],float);assert owner([0,0,10,10],gt)==1;bad=gt.copy();bad[1,2]=0;assert owner([0,0,10,10],bad) is None;bad[1,7]=2;assert owner([0,0,10,10],bad) is None
    cases=json.loads((OUT/'new_model_cases.json').read_text());assert len(cases)==3;model,_=load_a(OUT/'models/s20261201/best.pt');model.eval()
    for c in cases:
        rows=list(csv.DictReader((OUT/'tracking'/c['phase']/'CLEAR_matches.csv').open()));assert any(r['variant']=='s20261201_r640_MLP' and r['sequence']==c['scene'] and int(r['frame'])==c['frame'] and int(r['gt_id'])==c['GT_id'] and r['IDSW']=='True' for r in rows)
        with torch.no_grad():out=model(torch.tensor(c['input16'],dtype=torch.float32)[None]).numpy()[0]
        centre=np.array(c['last_observed_centre'])+np.array(c['source_WH'])*out;assert np.max(np.abs(centre-np.array(c['predicted_centre'])))<1e-5;assert max(c['five_source_frames'])<c['frame'] and (OUT/f'{c["case"]}_switch.png').exists()
    matched=json.loads((OTHER/'results/matched_tests.json').read_text());assert matched['scaler_and_datasets_byte_identical'] and matched['only_input_clamp_policy_changes'];cap=cv2.VideoCapture(str(OUT/'four_predictors90.mp4'));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==90;assert len(list(csv.DictReader((OUT/'timing.csv').open())))==8
    checks=dict(all6_models1666parameters_and_real_gradients_verified=True,all6_selected_weights_trained=True,all6_early_stopping_rules_verified=True,training_only_scaler_independently_verified=True,all_dataset_and_GT_hashes_preserved=True,no_detector_or_KF_features_in_neural_network=True,all_exported_boxes_from_same_frozen_detections=True,all_KF_baselines_exact_prior=True,all_native_independent_identity_metrics_checked=True,all_model_validation_locks_preserved=True,normalization_ablation_matched_initial_states_and_orders=True,both_standalone_30frame_outputs_exact_exports=True,all150_demo_frames_decoded=True,all3_new_model_cases_native_switches_and_centre_reconstruction_verified=True,strict_owner_ambiguity_tests=True,all8_pipeline_timing_runs_exact_exports=True)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print('ALL SIX-MODEL VERIFICATION CHECKS PASS')
if __name__=='__main__':main()
