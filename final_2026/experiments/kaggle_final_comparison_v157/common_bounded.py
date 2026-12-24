"""Use the original assets without editing their code or checkpoints."""
from pathlib import Path
import os,sys,json,hashlib
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(name,'1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ASSETS=Path(os.environ.get('V138_ASSETS','/content/V138_T4_assets')).resolve()
assert (ASSETS/'manifest.json').is_file(), f'Original assets not found: {ASSETS}'
sys.path.insert(0,str(ASSETS/'code'))
import run_colab as base
import torch,numpy as np,cv2
M=base.MANIFEST

def setup(device):
    device=torch.device('cuda:0' if device=='cuda' else device)
    if device.type=='cuda':assert torch.cuda.is_available(),'Select a Colab T4 GPU runtime.'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    np.random.seed(20261203);torch.manual_seed(20261203)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20261203);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    return device

def freeze_plan(out,plan):
    out=Path(out).resolve()
    if (out/'STARTED.json').exists():raise FileExistsError(f'Existing run: {out}. Use a new folder.')
    plan=dict(plan,original_asset_manifest_sha256=base.digest(ASSETS/'manifest.json'),
        original_runtime_sha256=base.digest(ASSETS/'code/run_colab.py'),
        addon_codes={p.name:base.digest(p) for p in Path(__file__).parent.glob('*.py')},
        scope='Only MOT17-04/05/11. No training, tuning, new data, or protected DanceTrack access.')
    base.save(out/'STARTED.json',plan);base.save(out/'plan_lock.json',dict(sha256=base.digest(out/'STARTED.json')))
    return plan

def check_scope(scenes,seeds):
    assert set(scenes)<=set(M['scenes']) and len(scenes)==len(set(scenes))
    assert set(seeds)<=set(M['seeds']) and len(seeds)==len(set(seeds))

def assert_plan(out,p):
    assert base.digest(out/'STARTED.json')==json.loads((out/'plan_lock.json').read_text())['sha256']
    assert base.digest(ASSETS/'manifest.json')==p['original_asset_manifest_sha256']
    assert base.digest(ASSETS/'code/run_colab.py')==p['original_runtime_sha256']
    for name,h in p['addon_codes'].items():assert base.digest(Path(__file__).parent/name)==h

def feed_hash(h,x):
    """Unambiguous exact-value digest; no rounding or tolerance."""
    if isinstance(x,torch.Tensor):return feed_hash(h,x.detach().cpu().numpy())
    if isinstance(x,np.ndarray):
        h.update(b'A');feed_hash(h,x.dtype.str);feed_hash(h,list(x.shape));h.update(np.ascontiguousarray(x).tobytes());return
    if isinstance(x,dict):
        h.update(b'D')
        for k in sorted(x):feed_hash(h,k);feed_hash(h,x[k])
        h.update(b'E');return
    if isinstance(x,(list,tuple)):
        h.update(b'L');feed_hash(h,len(x))
        for a in x:feed_hash(h,a)
        h.update(b'E');return
    if isinstance(x,np.generic):return feed_hash(h,np.asarray(x))
    payload=json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode();h.update(len(payload).to_bytes(8,'little'));h.update(payload)

def exact_digest(x):
    h=hashlib.sha256();feed_hash(h,x);return h.hexdigest()

def model_queries(qs):
    # recent_refs is the ONLY excluded field. It is offline audit provenance.
    return [dict(q,candidates=[{k:v for k,v in r.items() if k!='recent_refs'} for r in q['candidates']]) for q in qs]

def state_for_equivalence(own):
    return dict(frame=own.tracker.frame,next_id=own.tracker.next_id,
        tracks=[dict(id=q.id,box=q.box,last_seen=q.last_seen,confirmed=q.confirmed,state=q.state,x=q.filter.x,P=q.filter.P,R=q.filter.R) for q in own.tracker.tracks],
        replica={k:dict(box=v['box'],last_seen=v['last_seen'],confirmed=v['confirmed'],state=v['state'],x=v['filter'].x,P=v['filter'].P,R=v['filter'].R) for k,v in own.replica.tracks.items()},
        aliases=own.decoder.aliases)
