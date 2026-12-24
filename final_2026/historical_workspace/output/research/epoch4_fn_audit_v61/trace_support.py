import numpy as np
def snapshot(t,gallery):
 g=gallery.get(t.id);when=int(g[2]) if g is not None else None;gh=next((h for h in reversed(t.history) if h[0]==when),None)
 return dict(id=int(t.id),last_seen=int(t.last_seen),confirmed=bool(t.confirmed),state=t.state,box=t.box.copy(),history=list(t.history),gallery_frame=when,gallery_box=gh[1].copy() if gh is not None else None)
