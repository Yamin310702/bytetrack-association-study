"""Declared decoder correction: same trained heads, comparable bounded cost units."""
import ce_config as q
import ce_tracker as base
import numpy as np,torch,json,argparse
from assignment import hungarian
OLD=base.choose
def consistent(tracker,pool,indices,d,overlap,minimum,stage,predictions,vectors):
    if getattr(tracker,'neural',None) is None:return OLD(tracker,pool,indices,d,overlap,minimum,stage,predictions,vectors)
    groups=base.inputs(tracker,pool,indices,d,overlap,stage,predictions,vectors)
    nr,nc=overlap.shape;allowed=overlap>=minimum;score=overlap.copy()
    oldrows=[i for i,t in enumerate(pool) if t.confirmed and len(t.history)>=2 and 2<=tracker.frame-t.last_seen<=8]
    if oldrows:
        score[oldrows]=np.add(score[oldrows],tracker.gamma*np.tanh(tracker.scorer(np.stack([pool[i].vector for i in oldrows]),vectors[indices])),out=np.empty_like(score[oldrows]));allowed&=score>=minimum
    for g in groups:
        with torch.no_grad():logits=tracker.neural(torch.from_numpy(g['pair']),torch.from_numpy(g['query']),torch.from_numpy(g['base'])).numpy()
        margin=logits[:-1]-logits[-1];i=g['row'];jj=g['columns'];allowed[i,jj]&=margin>0
        sigmoid=lambda x:1/(1+np.exp(-np.clip(x,-60,60)))
        adjustment=.1*(sigmoid(margin)-sigmoid(g['base']))
        score[i,jj]=np.add(score[i,jj],adjustment,out=np.empty_like(score[i,jj]))
        tracker.nn_audits.append(dict(frame=tracker.frame,stage=stage,track_id=g['track_id'],candidates=len(jj),no_match_wins=bool(logits[-1]>=logits[:-1].max())))
    bonus=(min(nr,nc)+1)*(1+tracker.gamma);cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-(bonus+score),0.)
    return [(i,j) for i,j in hungarian(cost) if j<nc and allowed[i,j]]

def main(phase):
    q.freeze();original=q.OUT;q.OUT=q.HERE/'results_decoder_control'
    # Frozen features/head checkpoints are reused, not trained or selected again.
    for filename in ['checkpoints_frozen.json','groups.json','training_plan.json','training_summary.csv','data_checks.json','loss_tests.json','validation_category_summary.csv','validation_query_audit.csv']:
        target=q.OUT/filename;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            try:target.symlink_to(original/filename)
            except FileExistsError:pass
    if not (q.OUT/'models').exists():
        try:(q.OUT/'models').symlink_to(original/'models',target_is_directory=True)
        except FileExistsError:pass
    layout=json.loads((original/'layout.json').read_text());layout['OUT']=str(q.OUT);q.save(q.OUT/'layout.json',layout)
    supplement=dict(reason='Initial untrained optional decoder changed IDSW20->100 on seen development evaluation. Mixed cost units are a possible confound;control preserves original cardinality/IoU score when residual is zero.',
        rule='Same original IoU/identity gate. Candidate margin>0 required. score=old_score+0.1*(sigmoid(candidate-noMatch)-sigmoid(frozen_base));same old cardinality bonus,ownHungarian.',
        alpha=.1,not_tuned=True,no_retraining=True,all_heads_reused_sha256=json.loads((original/'checkpoints_frozen.json').read_text()),
        selection='No new checkpoint/seed/threshold selection;all3BCE and all3CE. Supplemental exploratory decoder experiment after initial evaluation,not untouched validation.',
        expected_control='Untrained zero-residual network must reproduce V12 baseline exports exactly,not merely similar metrics.')
    path=q.OUT/'decoder_plan.json'
    if path.exists():assert json.loads(path.read_text())==supplement
    else:q.save(path,supplement)
    saved_freeze=q.freeze
    q.freeze=lambda:json.loads((original/'plan.json').read_text())
    base.choose=consistent
    import importlib.util
    spec=importlib.util.spec_from_file_location('corrected_track',q.HERE/'track.py');track=importlib.util.module_from_spec(spec);spec.loader.exec_module(track);track.main(phase)
    # All scenes: decoder-only untrained function must be baseline-exact.
    for scene in q.c.split(phase):
        root=q.OUT/'tracking'/phase/'MOT17/trackers';a=np.loadtxt(root/'baseline/data'/f'{scene}.txt',delimiter=',');b=np.loadtxt(root/'untrained/data'/f'{scene}.txt',delimiter=',');np.testing.assert_array_equal(a,b)
    q.save(q.OUT/'tracking'/phase/'decoder_control_checks.json',dict(untrained_exact_baseline_full_exports=True,no_new_training=True,rank_adjustment_bounded=.1))
    print(phase,'CORRECTED DECODER BASELINE-EXACT CONTROL PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);main(p.parse_args().phase)
