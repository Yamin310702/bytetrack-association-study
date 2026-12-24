import common as c
import numpy as np
from labels import owner
base=np.array([[1,1,0,0,20,20,1,1,1],[1,2,50,0,20,20,1,1,1]],float);assert owner([0,0,20,20],base)==1;assert owner([100,100,120,120],base) is None
mixed=base.copy();mixed[1,2]=10;assert owner([0,0,22,20],mixed) is None
ignored=base.copy();ignored[1,2:6]=[0,0,20,20];ignored[1,6]=0;assert owner([0,0,20,20],ignored) is None
dup=base.copy();dup[1,2:6]=[0,0,20,20];assert owner([0,0,20,20],dup) is None
c.save(c.OUT/'label_rule_tests.json',dict(pure_owner=True,unowned_unknown=True,mixed_crop_rejected_even_with_single_IoU_owner=True,ignored_overlap_unknown=True,multiple_owner_unknown=True));print('LABEL TESTS PASS')
