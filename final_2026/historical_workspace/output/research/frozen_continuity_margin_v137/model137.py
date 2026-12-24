import common137 as c
import torch
from model135 import Separated
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Separated(d['norm'],True);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

