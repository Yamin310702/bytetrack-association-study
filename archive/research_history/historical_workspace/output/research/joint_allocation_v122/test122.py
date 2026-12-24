"""Mechanism tests for the new assignment protection, not model performance."""
import common122 as c
import numpy as np
from joint122 import protect
from features import assign

def main():
 a=np.ones((2,2),bool);ids=[10,20];ks=[0,1];lost=[False,True];baseline=[(10,0,'high',.5),(20,1,'recovery',.6)]
 # Strong row and incumbent margins permit a one-to-one safe-looking takeover.
 r=np.array([[.3,.2],[.9,.1]]);b,log=protect(r,a,lost,ids,ks,baseline,.5)
 assert b[1,0] and set(assign(r,b))=={(0,1),(1,0)}
 # Almost tied alternatives reject takeover despite beating the incumbent.
 r=np.array([[.3,.2],[.9,.89]]);b,log=protect(r,a,lost,ids,ks,baseline,.1);assert not b[1,0]
 # Beating own alternative is insufficient when incumbent is similarly strong.
 r=np.array([[.89,.2],[.9,.1]]);b,log=protect(r,a,lost,ids,ks,baseline,.1);assert not b[1,0]
 # Never open a gated edge; unknown geometry stays outside this experiment.
 gated=a.copy();gated[1,0]=False;b,_=protect(np.array([[.3,.2],[.9,.1]]),gated,lost,ids,ks,baseline,.5);assert not b[1,0]
 # Threshold equality is admissible, but exact score ties aren't superiority.
 r=np.array([[.4,.1],[.9,.2]]);b,_=protect(r,a,lost,ids,ks,baseline,.5);assert b[1,0]
 r=np.array([[.9,.1],[.9,.2]]);b,_=protect(r,a,lost,ids,ks,baseline,0.);assert not b[1,0]
 # Reference-pair order must not change row alternatives or eligibility.
 b,_=protect(np.array([[.3,.2],[.9,.89]]),a,lost,ids,ks,baseline,.1)
 b2,_=protect(np.array([[.3,.2],[.9,.89]]),a,lost,ids,ks,list(reversed(baseline)),.1);assert np.array_equal(b,b2)
 # A nonpositive row goes to its dummy rather than forcing an observation.
 assert assign(np.array([[-.1,-.2]]),np.ones((1,2),bool))==[]
 assert np.array_equal(a,np.ones((2,2),bool))
 result=dict(strong_margin_takeover=True,row_ambiguity_rejected=True,incumbent_ambiguity_rejected=True,gates_not_expanded=True,ties_not_superiority=True,baseline_order_invariance=True,no_match_dummy=True,input_mask_not_mutated=True)
 c.save(c.OUT/'mechanism_tests.json',result);print(result)
if __name__=='__main__':main()
