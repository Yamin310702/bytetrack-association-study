"""Reproduce environment array elision; verify explicit output preserves inputs."""
import study as s
import numpy as np,sys

def unsafe(n):
    a=np.ones((n,n));b=np.full((n,n),2.)
    c=a+b
    return float(a[0,0]),float(b[0,0]),float(c[0,0])
def safe(n):
    a=np.ones((n,n));b=np.full((n,n),2.)
    c=np.add(a,b,out=np.empty_like(a))
    assert np.all(a==1) and np.all(b==2) and np.all(c==3)
    return float(a[0,0]),float(b[0,0]),float(c[0,0])
def main():
    cases=[dict(size=n,unsafe=list(unsafe(n)),safe=list(safe(n))) for n in [10,100,203,300]]
    assert any(r['unsafe'][0]!=1 for r in cases),'This environment no longer reproduces the original issue; review correction provenance.'
    previous=s.HERE/'metric_audit_before_fix/selection_frozen.json'
    old=s.json.loads(previous.read_text());new=s.json.loads((s.OUT/'selection_frozen.json').read_text())
    s.save(s.OUT/'metric_allocation_checks.json',dict(python=sys.version.split()[0],numpy=np.__version__,cases=cases,
        unsafe_large_add_mutates_left_input=True,explicit_out_preserves_both_inputs=True,
        original_selection_snapshot_sha256=s.digest(previous),corrected_selection_snapshot_sha256=s.digest(s.OUT/'selection_frozen.json'),
        all3_selected_epochs_unchanged=all(old[str(seed)]['epoch']==new[str(seed)]['epoch'] for seed in s.SEEDS),
        all3_selection_hashes_unchanged=all(old[str(seed)]['selection_sha256']==new[str(seed)]['selection_sha256'] for seed in s.SEEDS),
        correction='Identity expanded cost np.add(fn,fp,out=new); native algorithms otherwise unchanged. Every scene checked against independent maximum-overlap identity oracle.',
        initial_metrics_archived='metric_audit_before_fix',training_checkpoints_not_retrained=True))
    print('PASS: allocation issue reproduced; explicit new output safe; corrected epoch choices checked.')
if __name__=='__main__':main()
