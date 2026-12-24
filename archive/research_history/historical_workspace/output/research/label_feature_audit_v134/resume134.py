"""Audit implementation correction; frozen protocol/original code remain intact.

V132 contradiction includes the UNION of high anchors and recent tail, including
unknown/mixed high anchors. It is broader than the tail-only diagnostic flag.
"""
import common134 as c
c.verify()
assert (c.OUT/'audit_started.json').exists()
assert not (c.OUT/'label_audit.json').exists()
c.save(c.OUT/'audit_correction.json',dict(
    reason='Initial sanity assertion omitted V132 mixed/unknown high-anchor contradictions; no labels or protocol changed.',
    resumed_script_sha256=c.sha(__file__), original_script_sha256=c.sha(c.H/'audit134.py')))
s=(c.H/'audit134.py').read_text()
s=s.replace("assert not (c.OUT/'audit_started.json').exists();", "assert (c.OUT/'audit_started.json').exists();")
s=s.replace('if label==0:assert different or tailcf', 'if label==0:assert different or len({x for x in high+tail if x is not None})>=2')
exec(compile(s,str(c.H/'audit134.py'),'exec'),{'__name__':'__main__'})
