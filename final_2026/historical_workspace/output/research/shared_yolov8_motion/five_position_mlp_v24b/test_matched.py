from pathlib import Path
import sys,json,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'five_position_mlp_v24'))
import settings_unclipped as s
from network_five import PositionMLP as Clipped
from network_unclipped import PositionMLP as Unclipped

def main():
    torch.set_num_threads(1);stats=json.loads((s.OUT/'scaler.json').read_text());checks=[]
    for seed in s.SEEDS:
        torch.manual_seed(seed);a=Clipped(stats['mean'],stats['std']);torch.manual_seed(seed);b=Unclipped(stats['mean'],stats['std']);assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items());aa=json.loads((s.previous.OUT/'models'/f's{seed}'/'summary.json').read_text());bb=json.loads((s.OUT/'models'/f's{seed}'/'summary.json').read_text());common=min(len(aa['order_hashes']),len(bb['order_hashes']));assert aa['order_hashes'][:common]==bb['order_hashes'][:common];checks.append(dict(seed=seed,initial_states_exact=True,common_epoch_orders_equal=common))
    x=b.mean[None]+100*b.std[None];assert torch.equal(b(x),b.net((x-b.mean)/b.std));assert s.digest(s.OUT/'scaler.json')==s.digest(s.previous.OUT/'scaler.json');assert s.digest(s.OUT/'data_inventory.json')==s.digest(s.previous.OUT/'data_inventory.json');s.save(s.OUT/'matched_tests.json',dict(models=checks,only_input_clamp_policy_changes=True,scaler_and_datasets_byte_identical=True,no_clipping_forward_verified=True));print('MATCHED NORMALIZATION TESTS PASS')
if __name__=='__main__':main()
