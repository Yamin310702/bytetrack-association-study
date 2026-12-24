import numpy as np,torch,hashlib,json

def hard_kind(y,selected_owner,anchor,selected_exists):
 positive=bool((y==1).any());negative=bool((y==0).any())
 if not positive:return 'no_match'
 if selected_exists and selected_owner is not None and selected_owner!=anchor:return 'wrong_person'
 if negative:return 'mixed_person'
 if not selected_exists:return 'missed_positive'
 return None

def fingerprint(scene,meta,p,q,y):
 h=hashlib.sha256(json.dumps([scene,int(meta[0]),int(meta[2]),int(meta[4])]).encode())
 for a in [p,q,y.astype(np.int8)]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()

def orders(n,h,seed,epoch):
 g=torch.Generator().manual_seed(seed+epoch*10000);control=torch.randperm(n,generator=g);experiment=control.clone();count=min(n//10,4*h)
 if count:
  locations=torch.randperm(n,generator=g)[:count];hard=torch.cat([torch.randperm(h,generator=g) for _ in range(4)])[:count];experiment[locations]=n+hard
 mask=experiment>=n
 assert torch.equal(control[~mask],experiment[~mask])
 if h:assert int(torch.bincount(experiment[mask]-n,minlength=h).max())<=4
 return control,experiment

def labels_from_owners(owners,allowners,anchor):
 y=np.array([-1 if o is None else int(o==anchor) for o in owners],np.int8)
 if not (y>=0).any():return None
 if not (y==1).any() and (None in allowners or anchor in allowners):return None
 return y
